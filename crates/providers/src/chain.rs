//! Fallback chain expressed as a composing `Provider`: try providers in order,
//! fall to the next on failure. This is how "local primary + API fallback"
//! (and home-mesh resilience) is realized - the kernel never learns about
//! fallback; it just calls one provider.

use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use oxio_core::{Ctx, OxioError, Provider, Request, Response, Result, StreamEvent};

pub struct ChainProvider {
    name: String,
    chain: Vec<Arc<dyn Provider>>,
}

impl ChainProvider {
    pub fn new(chain: Vec<Arc<dyn Provider>>) -> Self {
        Self {
            name: "chain".to_string(),
            chain,
        }
    }
}

/// Cancellation and timeout are user/kernel intent, not provider failure - never
/// fall through on them.
fn is_terminal(e: &OxioError) -> bool {
    matches!(e, OxioError::Cancelled | OxioError::Timeout)
}

/// Every endpoint that was tried, each with what it said. Reporting only the final
/// failure names an endpoint the user never chose and says nothing about the one they
/// did, so a chain of several reports all of them. A single failure is returned as-is:
/// there is nothing to disambiguate and its type is worth keeping.
fn chain_error(mut failures: Vec<(String, OxioError)>) -> OxioError {
    match failures.len() {
        0 => OxioError::NoProvider,
        1 => failures.remove(0).1,
        n => {
            let detail = failures
                .iter()
                .map(|(name, e)| format!("{name}: {e}"))
                .collect::<Vec<_>>()
                .join("; ");
            OxioError::Provider(format!("all {n} endpoints failed - {detail}"))
        }
    }
}

#[async_trait]
impl Provider for ChainProvider {
    fn name(&self) -> &str {
        &self.name
    }

    async fn complete(&self, req: Request, ctx: &Ctx) -> Result<Response> {
        let mut failures = Vec::new();
        for p in &self.chain {
            match p.complete(req.clone(), ctx).await {
                Ok(r) => return Ok(r),
                Err(e) if is_terminal(&e) => return Err(e),
                Err(e) => failures.push((p.name().to_string(), e)),
            }
        }
        Err(chain_error(failures))
    }

    async fn stream(
        &self,
        req: Request,
        ctx: &Ctx,
    ) -> Result<BoxStream<'static, Result<StreamEvent>>> {
        // Fall through only on failure to ESTABLISH the stream; once a provider
        // is streaming we are committed to it.
        let mut failures = Vec::new();
        for p in &self.chain {
            match p.stream(req.clone(), ctx).await {
                Ok(s) => return Ok(s),
                Err(e) if is_terminal(&e) => return Err(e),
                Err(e) => failures.push((p.name().to_string(), e)),
            }
        }
        Err(chain_error(failures))
    }
}

