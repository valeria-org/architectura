//! Admit one JSON response produced by an independently managed model sidecar.
//!
//! Usage:
//! `cargo run -p archsem-conformance --example external_oracle_consumer -- REQUEST RESPONSE`
//!
//! Either path may be `-` for standard input, but not both. This example never
//! starts the model or interprets a command line supplied by the artifact.

use std::error::Error;
use std::fs::File;
use std::io::{self, Read as _};

use archsem_conformance::external_oracle::{
    ExternalOracleRequest, ExternalOracleResponse, ExternalOracleResult,
};
use archsem_conformance::CORE_LIMITS;

fn main() -> Result<(), Box<dyn Error>> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let [request_source, response_source] = arguments.as_slice() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: external_oracle_consumer <request.json|-> <response.json|->",
        )
        .into());
    };
    if request_source == "-" && response_source == "-" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "request and response cannot both consume standard input",
        )
        .into());
    }

    let request_json = read_source(request_source, CORE_LIMITS.input_bytes)?;
    let response_json = read_source(response_source, CORE_LIMITS.input_bytes)?;
    let request = ExternalOracleRequest::load_json(&request_json, &CORE_LIMITS)?;
    let admitted =
        ExternalOracleResponse::load_json_for_request(&response_json, &request, &CORE_LIMITS)?;

    println!("case_id={}", admitted.request().case_id);
    println!(
        "model={} version={} revision={}",
        admitted.response().model.name,
        admitted.response().model.version,
        admitted.response().model.model_revision
    );
    println!(
        "request_sha256={}",
        admitted.response().request_binding.digest
    );
    match admitted.result() {
        ExternalOracleResult::Observed { observation } => println!(
            "status=observed events={} completion={:?}",
            observation.events.len(),
            observation.completion
        ),
        ExternalOracleResult::Unsupported { reason, detail } => {
            println!("status=unsupported reason={reason:?} detail={detail}");
        }
        ExternalOracleResult::Unavailable { reason, detail } => {
            println!("status=unavailable reason={reason:?} detail={detail}");
        }
        _ => println!("status=unknown-to-this-consumer"),
    }
    Ok(())
}

fn read_source(source: &str, limit: u64) -> io::Result<String> {
    if source == "-" {
        read_bounded(io::stdin().lock(), limit)
    } else {
        read_bounded(File::open(source)?, limit)
    }
}

fn read_bounded(reader: impl io::Read, limit: u64) -> io::Result<String> {
    let mut input = String::new();
    reader
        .take(limit.saturating_add(1))
        .read_to_string(&mut input)?;
    if input.len() as u64 > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("external-oracle input exceeds the {limit}-byte limit"),
        ));
    }
    Ok(input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reader_stops_at_one_byte_past_the_limit() {
        assert_eq!(read_bounded("four".as_bytes(), 4).unwrap(), "four");
        assert_eq!(
            read_bounded("five!".as_bytes(), 4).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
