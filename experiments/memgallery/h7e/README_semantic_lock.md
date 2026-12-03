# H7e.2 semantic lock
Unzip into experiments/memgallery/h7e next to existing protocol and decision files.
Run `python experiments/memgallery/h7e/lock_h7e_targets.py --self-test` then without --self-test.
Output: results/memgallery/h7e_target_inputs_v1. No inference. Do not edit the existing proxy pool, original QA wording, or pre-query decisions.
Reference summary generated using the actual uploaded packet and archives, uploaded inventory summary and metadata reconstructed from the packet with matching locked SHA256. The local run validates the actual local candidate file.
6 novel, 5 overlap, 1 invalid; 164 planned cells. Five novel targets ask historical image identity, which can be recovered via text and alias associations, not necessarily vision. Single model-assisted semantic review.
