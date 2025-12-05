
## Getting Started

### Prerequisites

- Python 3.9 or higher
- Docker (optional for containerized execution)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/exo.git
cd exo

# Set up environment variables for API keys
export OPENAI_API_KEY=your_openai_key
# or
export ANTHROPIC_API_KEY=your_anthropic_key
# or
export DEEPSEEK_API_KEY=your_deepseek_key

# For web search functionality
export TAVILY_API_KEY=your_tavily_key

# optional. I like seeing local time
export TZ=America/New_York

export POSTGRES_URI=postgresql://postgres:postgres@postgres:5432/exodb
```

### Running with Docker

```bash
# build
docker-compose build

# get it up
# use vscode to start the container to use type checking and python extensions
docker-compose -f docker-compose.test.yml up --detach
docker-compose up -d

# interactive freeform. exec will run on existing container and share shell env. run will spin up new container.
docker-compose exec exo /bin/bash
docker-compose -f docker-compose.test.yml exec exo-test /bin/bash

# evaluate task agent
python -m gaia.evaluate --num_samples 10 --num_threads 10

# optimize
python -m gaia.optimize --num_train_samples 10 --num_val_samples 10 --random_state 42 --num_threads 20

```

### Running locally

```bash
python -m exo.supervisor --question "What is the capital of France and what is its population?"
```

## Usage

## Development

### Upgrading Dependencies
Update `requirements.txt`

In container:
`uv pip compile requirements.txt -o requirements.lock`
this should update requirements.lock which Dockerfile uses

or just exec into container as root and install
`docker compose exec --user root exo bash`
`docker compose -f docker-compose.test.yml exec --user root exo-test bash`
`uv pip install -r requirements.txt`

## Deploy
IMPORTANT: digital ocean droplets are configured WITHOUT FIREWALL LOL
Turn one on. No inbound except ssh.
```
# copy whole project to droplet
rsync -avz /Users/alexchoi/Exo root@165.227.184.203:/root/

# give project ownership to droplet root user
ssh root@165.227.184.203 "chown -R root:root /root/Exo"

# SSH in and start
ssh root@165.227.184.203

# VANILLA DROPLET SETUP:

# ssh into vanilla droplet
ssh root@167.172.24.40

# forward ssh from local so my local ssh keys can be used for transfer
ssh -A root@165.227.184.203

# copy data from exo droplet into vanilla droplet. run on exo droplet, after previous ssh forward command
rsync -avzP /root/Exo root@167.172.24.40:/root/ \
--exclude data/mlflow.db \
--exclude data/mlartifacts/ \
--exclude data/logs/

# droplet setup

# test if password ssh is allowed. if no password prompt, it's good
ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no root@165.227.184.203

# remove password login, if needed
sudo bash -c 'cat >/etc/ssh/sshd_config.d/99-hardening.conf <<EOF
PasswordAuthentication no
PermitRootLogin prohibit-password
PubkeyAuthentication yes
EOF'
sudo systemctl reload sshd

# git credentials
git config --global credential.helper store


cd /root/Exo
docker compose build
docker compose up -d
tmux
docker compose exec exo bash

# after mlflow starts first time, you need to upgrade db
docker compose exec mlflow bash
cd data
mlflow db upgrade sqlite:////app/data/mlflow.db 

# digital ocean controls
doctl auth init
doctl compute droplet list

# scale up to s-4vcpu-8gb
doctl compute droplet-action power-off 517141277 --wait
doctl compute droplet-action resize 517141277 --size s-4vcpu-8gb --resize-disk=false --wait
doctl compute droplet-action power-on 517141277 --wait

# Scale back down when idle
doctl compute droplet-action power-off 517141277 --wait  
doctl compute droplet-action resize 517141277 --size s-1vcpu-2gb --wait
doctl compute droplet-action power-on 517141277 --wait

# copy droplet data back to local (caches, traces, etc)
rsync -avz --exclude='mlflow.db' root@165.227.184.203:/root/Exo/data /Users/alexchoi/Exo/ 

# back up mlflow db (if mlflow running, otherwise can just use rsync)
python scripts/backup_mlflow_db.py

# sync mlflow sqlite db backup to local
rsync --progress root@165.227.184.203:/root/Exo/data/mlflow_snapshot_20251105_224014.db /Users/alexchoi/Exo/data/

# sync mlflow sqlite db (only do this if mlflow not running) to named snapshot
rsync --progress root@165.227.184.203:/root/Exo/data/mlflow.db /Users/alexchoi/Exo/data/mlflow_snapshot_20251106_145300.db

# sync vanilla mlflow spans and db back to local, into separate vanilla data dir
mkdir -p /Users/alexchoi/Exo/data/vanilla/data/
rsync -avzP root@167.172.24.40:/root/Exo/data/mlartifacts /Users/alexchoi/Exo/data/vanilla/data/
rsync --progress root@167.172.24.40:/root/Exo/data/mlflow.db /Users/alexchoi/Exo/data/vanilla/data/

# sync regular exo mlflow spans and db back to local
rsync -avzP root@165.227.184.203:/root/Exo/data/mlartifacts /Users/alexchoi/Exo/data
rsync --progress root@165.227.184.203:/root/Exo/data/mlflow.db /Users/alexchoi/Exo/data/

# sync submission files to local
rsync -avzP root@165.227.184.203:/root/Exo/data/gaia/test_submissions/ /Users/alexchoi/Exo/data/gaia/test_submissions/

# sync logs
rsync -avzP root@165.227.184.203:/root/Exo/data/logs/gaia/ /Users/alexchoi/Exo/data/logs/gaia/


# sync the optimization data to local
rsync -avzP root@165.227.184.203:/root/Exo/data/exo-optimization/mlartifacts/ data/exo-optimization/mlartifacts/
rsync --progress root@165.227.184.203:/root/Exo/data/exo-optimization/mlflow.db data/exo-optimization/mlflow.db
```

## MLFlow
```bash
# ssh tunnel into box port 5000 to see mlflow ui
ssh -L 5001:127.0.0.1:5000 root@165.227.184.203

# ssh tunnel into vanilla box port 5000 to see mlflow ui
ssh -L 5002:127.0.0.1:5000 root@167.172.24.40
```
Remote available [here](http://localhost:5001/#/experiments).

Vanilla Remote available [here](http://localhost:5002/#/experiments).

## Tests

Unit tests w/o API calls are run in test container:

```bash
docker compose -f docker-compose.test.yml exec exo-test bash
pytest
```

Integration tests w/ API calls are run in dev container:
```bash
docker compose exec exo bash
pytest -m integration
```

## Helpful Scripts

Check instruction diffs between two saved modules. Example below checks module saved 10/20/25 vs whatever is currently configured as default 
```bash
python scripts/check_module_diffs.py data/compiled_dspy_modules/2025-10-20_17-40-23.json --base-path default
```

Check different answers final given for tasks to look for formatting problems
```bash
python -m scripts.analyze_answers --days 1
```

## MLFlow Logs
Provided by `mlflow` service in docker-compose.yml
At http://localhost:5000/

note: default mlflow traces / artifacts dir was 'mlruns', then 'mlartifacts'.
I want the data to be in 'data', and also make it easier to grant permissions to the container user.
so I moved mlartifacts to data/mlartifacts, then made a symlink from mlartifacts to data/mlartifacts BECAUSE the older trace metadata (in sqlite) point to the old paths. 
TLDR: mlflow is now configured to write to data/mlartifacts. mlartifacts is a symlink to allow older runs to load traces.


## Cursor
Cursor rules in
`.cursor/rules/python.mdc`
Adapted from [awesome-cursorrules](https://github.com/PatrickJS/awesome-cursorrules/blob/main/rules/python-llm-ml-workflow-cursorrules-prompt-file/.cursorrules)

## License

No license. This is a private repo.