# Open: host check-elision proof precision and transport

Owner: compiler maintainers/operator review. Reproduced on integrated
origin/main 569b9ab67fbaa095af433147569dab876834342c. No compiler patch or
language change made. See ../../CHECKS.md for analysis and reproduction commands.

Two follow-ups: consume valid list-index facts in host Rust emission, and
improve native arithmetic proofs when intermediates fit a carrier but not the
narrower result interval. Probes demonstrate emitted helpers; profiling or
release disassembly is required before attributing runtime cost. Do not remove
runtime guards from unproved accesses or relax the program's numeric semantics.
