//! A session-lifetime DNS cache for the provider HTTP clients.
//!
//! reqwest resolves the host on every request. Regular DNS is cached by the OS, but glibc
//! does not cache mDNS: a `.local` host is re-queried over multicast each time, and one
//! lost reply kills the turn. An endpoint does not move mid-session, so one lookup per
//! host is enough.

use std::collections::HashMap;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::{Arc, Mutex};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

type Cache = Arc<Mutex<HashMap<String, Vec<SocketAddr>>>>;

#[derive(Default)]
pub struct CachingResolver {
    cache: Cache,
}

impl CachingResolver {
    pub fn new() -> Self {
        Self::default()
    }

    fn cached(&self, host: &str) -> Option<Vec<SocketAddr>> {
        self.cache.lock().ok()?.get(host).cloned()
    }

}

fn store_in(cache: &Cache, host: &str, addrs: &[SocketAddr]) {
    if let Ok(mut c) = cache.lock() {
        c.insert(host.to_string(), addrs.to_vec());
    }
}

/// A link-local address needs a scope id that a resolver answer does not carry, so it can
/// never be connected to. avahi publishes one beside the A record; offering it would spend
/// an attempt on an address that cannot work.
fn usable(addr: &SocketAddr) -> bool {
    match addr {
        SocketAddr::V6(a) => !a.ip().is_unicast_link_local(),
        SocketAddr::V4(_) => true,
    }
}

impl Resolve for CachingResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        if let Some(addrs) = self.cached(&host) {
            let iter: Addrs = Box::new(addrs.into_iter());
            return Box::pin(async move { Ok(iter) });
        }
        // Own thread so a slow resolver never blocks the runtime. Once per host.
        let cache = Arc::clone(&self.cache);
        let (tx, rx) = futures::channel::oneshot::channel();
        let lookup_host = host.clone();
        std::thread::spawn(move || {
            let result = (lookup_host.as_str(), 0u16)
                .to_socket_addrs()
                .map(|it| it.filter(usable).collect::<Vec<_>>());
            let _ = tx.send(result);
        });
        Box::pin(async move {
            match rx.await {
                Ok(Ok(addrs)) if !addrs.is_empty() => {
                    store_in(&cache, &host, &addrs);
                    Ok(Box::new(addrs.into_iter()) as Addrs)
                }
                Ok(Ok(_)) => Err(resolve_error(format!("no usable address for '{host}'"))),
                Ok(Err(e)) => Err(resolve_error(format!("dns error for '{host}': {e}"))),
                Err(_) => Err(resolve_error(format!("dns error for '{host}': cancelled"))),
            }
        })
    }
}

fn resolve_error(msg: String) -> Box<dyn std::error::Error + Send + Sync> {
    Box::new(std::io::Error::other(msg))
}

pub fn shared() -> Arc<CachingResolver> {
    static SHARED: std::sync::OnceLock<Arc<CachingResolver>> = std::sync::OnceLock::new();
    SHARED
        .get_or_init(|| Arc::new(CachingResolver::new()))
        .clone()
}

const LOCAL_CONNECT: std::time::Duration = std::time::Duration::from_secs(8);
const REMOTE_CONNECT: std::time::Duration = std::time::Duration::from_secs(30);

pub fn connect_timeout_for(base_url: &str) -> std::time::Duration {
    if is_local(base_url) {
        LOCAL_CONNECT
    } else {
        REMOTE_CONNECT
    }
}

pub(crate) fn is_local(url: &str) -> bool {
    let authority = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split('/')
        .next()
        .unwrap_or_default();
    let host = host_only(authority)
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if host == "localhost" || host.ends_with(".local") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
        Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback() || (ip.segments()[0] & 0xfe00) == 0xfc00,
        Err(_) => false,
    }
}

pub fn client_with(connect: std::time::Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .dns_resolver(shared())
        .connect_timeout(connect)
        .build()
        .unwrap_or_default()
}

/// Send, and try once more when the connection itself failed. A failed connect means
/// nothing reached the server, so repeating it cannot run anything twice. A request that
/// was sent and then failed is never repeated.
pub async fn send(rb: reqwest::RequestBuilder) -> Result<reqwest::Response, reqwest::Error> {
    let again = rb.try_clone();
    match rb.send().await {
        Err(e) if e.is_connect() => match again {
            Some(again) => again.send().await,
            None => Err(e),
        },
        other => other,
    }
}

/// A bracketed IPv6 literal keeps its brackets, so its colons are not read as a port.
fn host_only(authority: &str) -> &str {
    if let Some(end) = authority.find(']') {
        return &authority[..=end];
    }
    match authority.rsplit_once(':') {
        Some((h, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => authority,
    }
}

/// Which step failed. reqwest reports one string for all of these, so an unresolvable
/// name, a refused port and a server that hung up are indistinguishable without this.
pub fn describe(e: &reqwest::Error, url: &str) -> String {
    let mut chain: Vec<String> = Vec::new();
    let mut src: Option<&(dyn std::error::Error + 'static)> = Some(e);
    while let Some(s) = src {
        chain.push(s.to_string().to_lowercase());
        src = s.source();
    }
    let detail = chain.join(": ");
    let host = url
        .split("://")
        .nth(1)
        .and_then(|rest| rest.split('/').next())
        .unwrap_or(url);
    if detail.contains("dns error")
        || detail.contains("failed to lookup")
        || detail.contains("no usable address")
        || detail.contains("name or service not known")
        || detail.contains("nodename nor servname")
    {
        // Name only: the port plays no part in resolution.
        return format!(
            "cannot resolve host '{}' - the name did not resolve on this machine, \
             so nothing was dialled. Check the name, or use the address directly.",
            host_only(host)
        );
    }
    // A connect timeout is also a connect error, so it has to be told apart first, or a
    // slow link is reported as a wrong port.
    if e.is_connect() && (e.is_timeout() || detail.contains("timed out")) {
        return format!(
            "{host} did not accept a connection in time, after one retry - the server may be \
             down or the link slow. For a slow link, raise connect_timeout (seconds) for this \
             provider."
        );
    }
    if e.is_connect() {
        return format!(
            "cannot connect to {host} - the name resolved but the connection was refused \
             or unreachable. Check the port and that the server is listening."
        );
    }
    if e.is_timeout() {
        return format!("{host} did not answer in time");
    }
    if e.is_body() || e.is_decode() {
        return format!("{host} answered but the response could not be read: {e}");
    }
    format!("request to {host} failed: {e}")
}

