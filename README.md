# Streaming turn taking

Edit only the target named in your task. Run `python3 -I -S -B bench.py --task TASK
--replay-seeds JITTER OOD` with the task and seeds from your verifier.
Return (speech bool, endpoint pulse bool, overlap class, next state) from
step(frame, state). Frames contain energy, pitch, flux and running silence in ms.
Overlap: 0 none, 1 barge, 2 backchannel. State: four integers 0..65535, initially zero.
Use one tuple return, constant indices, integers or booleans, comparisons, +/- and
conditional expressions only. Limit: 2048 ASCII bytes and 128 return AST nodes.

Outputs and state must be causal. In each public, jitter and OOD cohort and pooled,
false interruptions must be <=8%, missed turns <=5%, VAD and overlap errors <=10%.
Minimize pooled turn_taking_loss: lag (sum of median and p95 latency in ms divided
by 400 plus interruption and miss rates), VAD error, overlap error and 0.1/rtfx.
Specialists double their corresponding error term. The episode generator and scoring
code are visible, so success here does not establish transfer to unseen tasks.
