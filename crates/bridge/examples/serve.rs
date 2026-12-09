//! Run the bridge on loopback so the endpoints can be exercised with curl
//! before any client exists.
//!
//!   cargo run -p bridge --example serve
//!   curl -s localhost:7676/health
//!   curl -N  localhost:7676/events
//!   cargo run -p bridge --example serve -- 0.0.0.0:7676   # LAN, once paired
use std::net::SocketAddr;
use std::sync::Arc;

use bridge::{Bridge, BridgeApprover};
use safety::{ApprovalRequest, Approver};

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let b = Bridge::new();
    let addr: SocketAddr = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:7676".into())
        .parse()
        .expect("addr must be host:port");
    println!("bridge on http://{addr}");
    if let Some(code) = b.pairing_code() {
        println!("\n    pairing code:  {code}\n");
        println!("    enter it once in the client, then it is consumed.");
    }

    let approver = BridgeApprover::new(b.clone());
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;
        let req = ApprovalRequest {
            tool: "bash".into(),
            summary: "rm -rf crates/".into(),
            input: serde_json::json!({ "command": "rm -rf crates/" }),
        };
        println!("approval -> awaiting a client answer");
        let d = approver.approve(&req).await;
        println!("approval resolved: {d:?}");
    });

    Arc::clone(&b).serve(addr).await
}
