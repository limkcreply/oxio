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

    #[cfg(test)]
    fn store(&self, host: &str, addrs: &[SocketAddr]) {
        store_in(&self.cache, host, addrs);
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

/// Bounds connection setup only, never the request: a local model may take minutes to
/// generate, while a dead endpoint should say so in seconds.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(8);

pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .dns_resolver(shared())
        .connect_timeout(CONNECT_TIMEOUT)
        .build()
        .unwrap_or_default()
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddrV4, SocketAddrV6};
    use std::str::FromStr;

    #[test]
    fn link_local_ipv6_is_not_offered() {
        let ll = SocketAddr::V6(SocketAddrV6::new(
            "fe80::1".parse::<Ipv6Addr>().unwrap(),
            8080,
            0,
            0,
        ));
        assert!(!usable(&ll));
    }

    #[test]
    fn routable_addresses_are_offered() {
        let v4 = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 10), 8080));
        let v6 = SocketAddr::V6(SocketAddrV6::new(
            "2001:db8::1".parse::<Ipv6Addr>().unwrap(),
            8080,
            0,
            0,
        ));
        assert!(usable(&v4));
        assert!(usable(&v6));
    }

    #[test]
    fn a_cached_host_is_reused() {
        let r = CachingResolver::new();
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 10), 0));
        assert!(r.cached("model-box.local").is_none());
        r.store("model-box.local", &[addr]);
        assert_eq!(r.cached("model-box.local"), Some(vec![addr]));
    }

    #[test]
    fn the_shared_resolver_is_one_instance() {
        assert!(Arc::ptr_eq(&shared(), &shared()));
    }

    #[test]
    fn host_only_strips_a_port_and_leaves_ipv6_literals_intact() {
        assert_eq!(host_only("model-box.local:8080"), "model-box.local");
        assert_eq!(host_only("model-box.local"), "model-box.local");
        assert_eq!(host_only("192.0.2.10:8080"), "192.0.2.10");
        assert_eq!(host_only("[2001:db8::1]:8080"), "[2001:db8::1]");
        assert_eq!(host_only("host:notaport"), "host:notaport");
    }

    #[tokio::test]
    async fn the_resolve_path_answers_from_cache_without_asking_the_os() {
        // Seeded with a name the OS cannot resolve: an answer proves the cache was used.
        let r = CachingResolver::new();
        let pinned = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 10), 0));
        let host = "definitely-not-a-real-host-oxio.local";
        r.store(host, &[pinned]);
        let got = r
            .resolve(Name::from_str(host).unwrap())
            .await
            .expect("cache must answer for a name the OS cannot resolve")
            .collect::<Vec<_>>();
        assert_eq!(got, vec![pinned]);
    }

    #[tokio::test]
    async fn an_unresolvable_host_says_so_instead_of_blaming_the_request() {
        // A name that does not resolve must not read as a failure to send the request.
        let c = client();
        let err = c
            .get("http://no-such-host-oxio-test.local:8080/v1/models")
            .send()
            .await
            .expect_err("must not resolve");
        let msg = describe(&err, "http://no-such-host-oxio-test.local:8080/v1/models");
        assert!(
            msg.contains("cannot resolve host"),
            "expected a resolution verdict, got: {msg}"
        );
        assert!(msg.contains("no-such-host-oxio-test.local"), "got: {msg}");
    }

    #[tokio::test]
    async fn a_refused_port_is_reported_as_a_connection_fault_not_a_name_fault() {
        let c = client();
        let err = c
            .get("http://127.0.0.1:1/v1/models")
            .send()
            .await
            .expect_err("nothing listens on port 1");
        let msg = describe(&err, "http://127.0.0.1:1/v1/models");
        assert!(
            msg.contains("cannot connect to"),
            "expected a connection verdict, got: {msg}"
        );
        assert!(!msg.contains("cannot resolve host"), "got: {msg}");
    }
}
