use palaver_math::PalaverSession;

fn main() {
    let mut session = PalaverSession::with_params(0.5, 100);
    session
        .add_participant(&[1.0, 0.0], Some("conservative"), 1.0)
        .unwrap();
    session
        .add_participant(&[0.0, 1.0], Some("progressive"), 1.0)
        .unwrap();
    session
        .add_participant(&[0.5, 0.5], Some("moderate"), 1.0)
        .unwrap();
    let prop = session.add_proposal(&[0.4, 0.4], None).unwrap();
    session.vote(0, prop).unwrap();
    let result = session.compute_consensus();
    println!(
        "center={:?} confidence={:.3} rounds={} converged={}",
        result.position, result.confidence, result.rounds, result.converged
    );
}
