"""Writes TipTrack_final.ipynb (Colab launcher for run_all.py)."""
import json

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# TipTrack final suite (CS230)

**Runtime > Change runtime type > A100 GPU** (L4 also works; it is slower, so fewer low-priority runs finish).
Then **Runtime > Run all**. Keep this tab open and the laptop awake and plugged in.

Expects this Drive folder: `MyDrive/tiptrack_final/` with `tiptrack_cache.tar`, `run_all.py`, `analysis.py`, `tiptrack.py`.

* Checkpoints and finished runs go to `MyDrive/tiptrack_final/work/`. Results (CSV, LaTeX, figures, `results.md`) go to `MyDrive/tiptrack_final/results/` and are rebuilt after **every** finished run.
* If the runtime disconnects, just **Run all** again. Finished runs are skipped and the unfinished one resumes from its last checkpoint (every 500 steps).
* Runs go in priority order: P0 main rows + label refinement (seed 0), P1 seeds 1-2, P2 self-training, P3 loss ablations, P4 architecture ablations, P5 extra seeds.""")

code("""from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive/tiptrack_final'
import os, subprocess, time
os.chdir(D)
!pip -q install segmentation-models-pytorch==0.6.0 tifffile scikit-image
!nvidia-smi --query-gpu=name,memory.total --format=csv
!free -g | head -2""")

code("""# Unpack the 2x-downsampled data cache to local disk (fast I/O): ~1 min
if not os.path.exists('/content/cache/frames.csv'):
    !tar -xf {D}/tiptrack_cache.tar -C /content
!ls /content/cache; ls /content/cache/prep | wc -l""")

code("""# Launch the suite in the background. It survives this cell being interrupted; re-running this cell is safe
# (it will not start a second copy while one is running).
running = subprocess.run(['pgrep', '-f', 'run_all.py run'], capture_output=True).stdout.strip()
if running:
    print('already running, pid', running.decode())
else:
    cmd = f'nohup python {D}/run_all.py run --data /content/cache --work {D}/work --results {D}/results >> {D}/run.log 2>&1 &'
    os.system(cmd); time.sleep(5); print('launched'); print(open(f'{D}/run.log').read()[-1500:])""")

code("""# Monitor: prints progress every 2 min until everything finishes (keeps the session busy).
# Stopping this cell does NOT stop training.
import re
def status():
    log = open(f'{D}/run.log').read()
    done = sorted(os.listdir(f'{D}/work/runs')) if os.path.exists(f'{D}/work/runs') else []
    done = [r for r in done if os.path.exists(f'{D}/work/runs/{r}/done.json')]
    lines = [l for l in log.splitlines() if l.startswith('===') or 'done in' in l or 'Traceback' in l or 'Error' in l]
    print(time.strftime('%H:%M:%S'), f'{len(done)} runs finished'); print('\\n'.join(lines[-6:]))
    steps = [l for l in log.splitlines() if l.strip().startswith('{"step"')]
    if steps: print('  last:', steps[-1].strip()[:150])
    return 'ALLDONE' in log
while True:
    alive = subprocess.run(['pgrep', '-f', 'run_all.py run'], capture_output=True).stdout.strip()
    fin = status()
    if fin or not alive:
        print('finished' if fin else 'process not running: re-run the launch cell'); break
    time.sleep(120)""")

code("""# Results so far (safe to run at any time)
from IPython.display import Markdown, Image, display
display(Markdown(open(f'{D}/results/results.md').read()))
for f in ['qualitative_vanish', 'lambda_sweep', 'tip_growth_vs_depth']:
    p = f'{D}/results/figures/{f}.png'
    if os.path.exists(p): display(Image(p))
!cat {D}/results/failures.log 2>/dev/null | tail -30""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("TipTrack_final.ipynb", "w"), indent=1)
print("wrote TipTrack_final.ipynb")
