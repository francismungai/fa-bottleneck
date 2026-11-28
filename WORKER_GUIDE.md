# Worker guide

**The project in three sentences.** We test how narrow and how deep a plain neural network can get
before learning with *random feedback* (feedback alignment, FA, and direct feedback alignment, DFA) stops
working, compared with ordinary backpropagation (BP). Every experiment is a short, fully seeded training
run on MNIST or Fashion-MNIST, and the study is split into three slots (w1, w2, w3) that anyone can run.
You run your slot with a few commands; the lead collects everyone's zips and builds the results.

**Shared Drive folder for submissions:**
> **TODO (lead): paste the link to the shared Google Drive folder `fa-bottleneck-submissions/` here.**

## Quick start (Colab in a browser: nothing to install)

1. **Once:** open the shared folder link above in Google Drive, click the folder name, then
   **Organize -> Add shortcut -> My Drive**.
2. Open the runner notebook:
   **https://colab.research.google.com/github/francismungai/fa-bottleneck/blob/main/notebooks/colab_runner.ipynb**
3. In the settings cell, set `WORKER` to your slot (section 2) and `OPERATOR` to your name.
4. **Runtime -> Run all.** Approve the Google Drive pop-up. Keep the tab open.
5. If the session ends before your slot is done, open the notebook again and **Run all**; it continues where
   it stopped. Its last cell copies your result zips into the shared folder, so there is nothing to upload.

Tell the lead when you start, when you finish, and about anything marked FAIL. The rest of this guide is
reference: other platforms, details and troubleshooting.

**Contact:** the project lead (Kirk Mungai). Report any failed `fab check`, any error you cannot fix with the
table below, and when you finish or stop.

## 1. Which platform

| You have | Use |
|---|---|
| A browser and a Google account | **Colab in the browser** (`notebooks/colab_runner.ipynb`): easiest, results land on your Google Drive |
| Colab Pro, and Linux, macOS or Windows with WSL | **Colab CLI** (`python -m fab colab start`), section 4 |
| A Kaggle account | **Kaggle** (fallback; the GPU queue can take hours), `notebooks/kaggle_runner.ipynb` |
| A machine with Python 3.11 | **Local**: the commands in section 3 |

Expected speed (from Phase 0 timing): see PROGRESS.md, "Compute".

## 2. Your slot

| Slot | Runs, in order | Runs |
|---|---|---|
| w1 | Tier 1 MNIST, then Tier 3 MNIST | about 510 (about 2.5 T4-hours) |
| w2 | Tier 1 Fashion-MNIST, then Tier 3 Fashion-MNIST | about 510 (about 2.5 T4-hours) |
| w3 | Tier 2 (both datasets), then Tier 4 | about 760 (about 4.5 T4-hours) |

Never run a slot that someone else is running. To take over a slot that has been started, restore its newest
results zip first (section 3) and tell its previous operator to stop.

## 3. Commands (any platform with a terminal)

```
# one-time setup
git clone https://github.com/francismungai/fa-bottleneck.git
cd fa-bottleneck
git checkout v1.0.2                    # the tag in assignments/RELEASE (not v1.0 or v1.0.1)
pip install -e .

# before your first run: tests, a 2-epoch smoke run and the calibration check (about 5-10 min)
python -m fab check --worker w2 --operator "Your Name"

# run your slot; stops starting new runs after --hours, then writes your submission zips
python -m fab run --worker w2 --hours 5            # add --parallel 2 on a GPU

# progress
python -m fab status --worker w2

# make submission zips by hand (run does this at the end of every session)
python -m fab package --worker w2

# new session without your old run folder (e.g. a new machine): restore first
python -m fab restore --worker w2 path/to/w2_results_<time>.zip
```

`fab run` is safe to stop at any time (Ctrl+C or a lost session): finished runs are kept and skipped next
time; the run in progress starts again from the beginning.

## 4. Colab Pro from a terminal (Colab CLI)

No browser needed apart from one Drive approval per start (below). Set up once:

```
git clone https://github.com/francismungai/fa-bottleneck.git && cd fa-bottleneck
python3 -m venv .venv && .venv/bin/pip install -e .
uv tool install google-colab-cli       # or: pip install google-colab-cli
colab usage                            # first use opens a login link; paste the code it shows
```

Then each time (`git pull` first is fine: `colab start` always runs the tag in assignments/RELEASE, so you do
not need to check the tag out for this route):

```
.venv/bin/python -m fab colab start --worker w2 --parallel 2 --hours 10 --gpu T4
.venv/bin/python -m fab colab status   # from another terminal
.venv/bin/python -m fab colab stop     # stop early: packages, downloads your zips, releases the runtime
```

When the time budget ends (or every run is done), `colab start` packages your results, **downloads the zips
into `submissions/<slot>/`** on your machine and releases the runtime. `fab colab pull` is only needed if that
download was missed (it starts a small CPU runtime and asks for one more Drive approval).

**One slot or the whole study.** `--worker all` runs w1, w2 and w3 in one session, Tier 1 first: about 9 hours
and 11 compute units on a T4, so `--hours 10`. Use it when nobody else is running a slot.

**Approve Google Drive once per runtime.** Shortly after `colab start` (and `colab pull`) begins, it shows a
Google link and waits. Open the link in your browser (from WSL, copy it: it will not open by itself), approve
access to your Drive, go back to the terminal and press Enter. Google asks for this on every new runtime, so
stay at the keyboard for the first few minutes of each start. Everything after that runs unattended.

`colab start` keeps polling every 10 minutes. Ctrl+C detaches without stopping the runtime;
`python -m fab colab watch` reattaches. Results are written to `MyDrive/fa-bottleneck-runs/<slot>/` either way.
Runs keep going if your machine loses contact: in the Phase 0 test the poller was cut off for 6 minutes and
the runtime went on from run 1 to run 19. You do not need to keep `colab start` attached, but do reattach
(`python -m fab colab watch`) every few hours: the poller is what packages, downloads your zips and releases
the runtime when the time budget ends.

`--parallel 2` on a T4 is the recommended setting (DECISION D-31). `--parallel 3` is about 4% faster but leaves
less memory and CPU headroom.

## 5. Running from WSL on Windows

The Colab CLI and long runs work from WSL, but WSL and VS Code can disconnect, and a disconnected terminal
kills whatever was running in it. Run every long command inside **tmux**, which keeps it alive in the
background:

```
mkdir -p ~/fab-tmux-logs
tmux ls                                                   # is a session for this job already running?
tmux new-session -d -s fab-w2 'cd ~/fa-bottleneck && .venv/bin/python -m fab colab start --worker w2 --parallel 2 --hours 10 --gpu T4 2>&1 | tee ~/fab-tmux-logs/fab-w2.log'
tmux attach -t fab-w2                                     # attach now: approve the Drive link, press Enter
#   detach again (leave it running): press Ctrl+b, release, then press d
tmux attach -t fab-w2                                     # reattach later, from any terminal
tail -f ~/fab-tmux-logs/fab-w2.log                        # or just read the log
```

Never start a second session for the same job; check `tmux ls` first.

**Keep Windows awake while plugged in** (the runtime is kept alive from your laptop):
Settings -> System -> Power & battery -> Screen and sleep -> "When plugged in, put my device to sleep after":
**Never**. Leave the laptop plugged in. Closing the lid may still sleep it: Control Panel -> Power Options ->
"Choose what closing the lid does" -> When plugged in: **Do nothing**.

If WSL itself restarts, tmux sessions are lost too. Finished runs are safe (on Drive, or in your run folder);
start the same command again and it continues.

## 6. Submitting

**Colab notebook:** its last cell does this for you (run it again at any time to copy the newest zips).
**Every other platform:** after every session, and at least once a day, upload the two newest zips
(`<slot>_results_<time>.zip` and `<slot>_ckpts_<time>.zip`) to your folder in the shared Drive folder above.
Results zips are cumulative, so the newest one replaces older ones; checkpoint zips are incremental, so upload
every one. Never push to git. **Tier 1 zips are due by Nov 30.**

Where `fab` writes them: Colab notebook `MyDrive/fa-bottleneck-runs/<slot>/submit/`, Colab CLI
`submissions/<slot>/` on your machine, Kaggle `/kaggle/working/submit/`, local `submit/`.

## 7. When something fails

| Problem | What to do |
|---|---|
| `Refusing to start: HEAD is not at release tag` | `git checkout v1.0.2` (the tag in assignments/RELEASE); undo local edits with `git status` / `git restore .` |
| `fab check` calibration FAIL (difference above 1%) | Stop. Send the lead the CHECK entry from your log (`<run folder>/<slot>/LOG.md`) |
| `fab check` tests FAILED | Stop and send the lead the output |
| Session ended mid-run | Start the same command again; finished runs are skipped |
| Runs show `failed` in `fab status` | Note it in your log, tell the lead; `fab run --retry-failed` reruns them |
| Runs show `diverged` | Normal for some learning rates; nothing to do |
| Out of GPU memory with `--parallel` | Restart with a smaller `--parallel` |
| Notebook: "shared folder not found" | Do Quick start step 1, then run the last cell again |
| Notebook: `GPU: NONE` | Runtime -> Change runtime type -> T4 GPU, then Run all (no GPU free: try later) |
| Colab CLI asks to log in every time (WSL) | Install the keyring file backend: `uv tool install --force google-colab-cli --with keyrings.alt`, then log in once |

Write anything unusual in your log, `<run folder>/<slot>/LOG.md` (`fab check` and `fab run` also add entries there).
