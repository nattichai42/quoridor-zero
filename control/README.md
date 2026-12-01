# Remote stop switch

`STOP` is watched by training sessions started with
`--stop-url https://raw.githubusercontent.com/nattichai42/quoridor-zero/main/control/STOP`
(the Kaggle notebook does this).

To stop a running session **without losing its progress**: edit `STOP` on GitHub, change its text
to anything different (for example the current date and time), and commit. Within about 5 minutes
the session ends its current iteration early, trains on the games played so far, saves, and exits
normally. On Kaggle the version then completes and its output is kept, so the next session resumes
from it.

Only a *change* during a session counts: the text seen when the session started is its baseline,
so you never need to change it back.
