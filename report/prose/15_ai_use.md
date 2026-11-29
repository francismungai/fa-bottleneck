The study design (SPEC.md) was written by the project lead. Claude Code (Anthropic, model Claude Opus 5.5),
working in the lead's repository under the lead's direction and with the lead's approval for every GPU
allocation, release and departure from the spec:
- wrote the code in `src/fab/`, the tests, the runner notebooks and the project documents;
- ran the Phase 0 tests, timing runs and checks;
- launched and monitored every study run on Google Colab through the Colab command-line interface (the lead
  approved each Google Drive authorisation in the browser);
- collected and merged the results, investigated anomalies (including an independent recomputation of
  alignment values from checkpoints), and proposed the follow-up runs, which the lead approved;
- drafted every prose section of this dossier marked as agent-written, and used a web-reading sub-agent to
  check claims about the cited papers (two of them, Crick 1989 and Lillicrap et al. 2016, could not be read
  and are marked as not re-checked).

Every number in the tables and figures is computed from run files by `aggregate.py` and `plots.py`; none was
typed by hand or by an AI. The agent-written prose was checked against the tables by the agent; the authors
must still check it before using it in the paper. Update this section with any other AI tools used to write the
paper.
