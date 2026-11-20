# Setting Up AdaptOS on a New Laptop

**Important:** GitHub has all the **code**, but not the **trained models, MLflow history or datasets**. Those live only on the laptop where they were created, inside Docker volumes and the `data/` folder. They are kept out of git because they are large.

There are two ways to set up a new laptop:

| | Path A: start from zero | Path B: copy a trained setup |
|---|---|---|
| What you get | A fresh system that you train yourself | An exact copy of the existing setup (all versions, all MLflow history) |
| Time | About 4 hours (mostly CPU training) | About 30 minutes |
| Manual walkthrough Step 4 (v4 vs v1) | Won't work: you only have v1 | Works |

**Use Path B** for a presentation. Path A proves everything can be rebuilt from scratch.

## Steps for both paths

**1. Install on the new laptop:**

- **Git:** https://git-scm.com
- **Python 3.11:** https://python.org. Tick "Add to PATH" during install.
- **Docker Desktop:** https://docker.com. Start it and let it finish loading.
- Needs: 16 GB RAM recommended, about 15 GB free disk space, and internet.

**2. Download the code:**

```powershell
git clone https://github.com/aaditya3301/adaptOS.git
```

```powershell
cd adaptOS
```

**3. Create the Python environment:**

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks this with a "running scripts is disabled" error, skip activation. Instead, write `.venv\Scripts\python.exe` wherever the steps below say `python`.

**4. Install the libraries** (about 5–10 minutes; downloads PyTorch):

```powershell
python tasks.py install
```

## Path A: start from zero

**A1. Start the stack.** The first run builds images, about 10 minutes:

```powershell
python tasks.py up
```

**A2. Build the datasets.** About 1 minute; downloads from Hugging Face:

```powershell
python tasks.py data
```

**A3. Train the 3 adapters.** About **2 hours** on CPU, with the laptop at 100%:

```powershell
python tasks.py train
```

**A4. Test them and make them "champion".** About **1–1.5 hours** on CPU:

```powershell
python tasks.py evaluate
```

**A5. Train the router.** About 3 minutes:

```powershell
python tasks.py router
```

**A6. Restart the gateway** so it loads the new models:

```powershell
docker compose restart gateway
```

**A7. Check** http://localhost:8000/ready. It should say `"ready"`, and http://localhost:8000/models should show all versions at `"1"`.

The times in A3 and A4 were measured on an AMD Ryzen 5 5600H laptop. A slower laptop can take longer.

## Path B: copy a trained setup

**On the OLD laptop**, inside the project folder:

**B1. Stop the stack:**

```powershell
python tasks.py down
```

**B2. Export the saved data** into 3 backup files. Each command runs once:

```powershell
docker run --rm -v adaptos_pgdata:/data -v ${PWD}:/backup alpine tar czf /backup/pgdata.tgz -C /data .
```

```powershell
docker run --rm -v adaptos_mlartifacts:/data -v ${PWD}:/backup alpine tar czf /backup/mlartifacts.tgz -C /data .
```

```powershell
docker run --rm -v adaptos_gatewaycache:/data -v ${PWD}:/backup alpine tar czf /backup/gatewaycache.tgz -C /data .
```

**B3. Copy** `pgdata.tgz`, `mlartifacts.tgz` and `gatewaycache.tgz` to the new laptop with a USB drive or Google Drive, and put them inside its `adaptOS` folder.

**On the NEW laptop**, after steps 1–4:

**B4. Restore the data.** Each command runs once:

```powershell
docker run --rm -v adaptos_pgdata:/data -v ${PWD}:/backup alpine tar xzf /backup/pgdata.tgz -C /data
```

```powershell
docker run --rm -v adaptos_mlartifacts:/data -v ${PWD}:/backup alpine tar xzf /backup/mlartifacts.tgz -C /data
```

```powershell
docker run --rm -v adaptos_gatewaycache:/data -v ${PWD}:/backup alpine tar xzf /backup/gatewaycache.tgz -C /data
```

**B5. Start everything:**

```powershell
python tasks.py up
```

**B6. Rebuild the dataset files.** About 1 minute. They come out identical, and MLflow recognizes them:

```powershell
python tasks.py data
```

**B7. Check** http://localhost:8000/models. It should show the same versions as the old laptop, for example `"sql": "4"`.

Grafana and Prometheus come back automatically. Only their old graph history isn't copied, which isn't needed.

**Path B has not been tested end to end yet.** The backup and restore commands are standard Docker, but do a trial run before presentation day.

## Viewing everything

| Open this | To see |
|---|---|
| http://localhost:8000/docs | Ask the AI questions |
| http://localhost:5000 | MLflow: all model versions, scores and runs |
| http://localhost:3000 | Grafana dashboard (`admin` / `admin`) |
| http://localhost:9090 | Prometheus metrics and alert rules |

To present it step by step, follow [MANUAL_WALKTHROUGH.md](MANUAL_WALKTHROUGH.md).

To stop everything: `python tasks.py down`. **Never run `python tasks.py reset`**: it deletes all saved models and history.
