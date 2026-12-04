# Phase 2A offline replay fixtures

Each `archive` entry records the source solution path, SHA-256, status, and reason. These Phase 2A solutions predate `validation.extracted_payload`. The fixtures preserve the saved adjusted anchors and route decisions. They contain no images, model response text, or network instructions.

| Cases | Replay input |
| --- | --- |
| `b01`, `q01`, `q06`, `q07` | Saved anchors and candidate frames. Topology and classification inputs were reconstructed from the saved task descriptions, slots, and geometry. The `q01` input recreates shared classification IDs and also includes the exact archived answers and exam text-slot metadata. |
| `q04`, `q10`, `b09` | Saved anchors and frames recovered locally from the problem images. The `q04` left frame uses the observed end-on center. Its repeated front curve specification reproduces the archived duplicate-name error using the observed E–F–G curve. The original duplicate-producing response is unavailable. |
| `q12`, `q13`, `b07`, `b08` | Observations preserved by the failed alignment, with the archived top offsets and reported conflict limits. Reapplying the orthographic checks reproduces each conflict. |
| `b04`, `b05` | Saved candidate projections and frames for the overlay regression. The target rectangle is the top-view panel below OX and left of the fold datum. |

Assembly cases start at the post-alignment boundary. The calibration cases rerun the local alignment check. The suite separately feeds a recorded JSON object through the descriptive solve and writes `solution.json` to verify capture at the model-response boundary.

The seven `*_extraction.json` files capture the unedited `validation.extracted_payload` and route decision from the named Tier 2 solutions. They also identify the original problem image and its SHA-256. Blind images come from this repository, and Final Exam images come from the read-only sibling `gongtu-agent` checkout. The tests replay through the real SoM extraction, local calibration, and solver with only the model response mocked. The test code supplies corrected second responses for the retry cases.

The eight `*_debug2.json` files preserve the Tier 2 responses for `b07`, `b08`, `b09`, `q01`, `q04`, `q10`, `q12`, and `q13` used in Debug Loop #2. Each file records the source solution and original image hashes. Blind scoring uses the existing `blind_18` references. The q10, q12, and q13 tests replay the recorded response on both attempts to check the feedback and final status.
