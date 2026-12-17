# Generative AI su STL10

Progetto per generare immagini RGB da 96×96 pixel nelle dieci classi di STL10. I tre modelli previsti sono VAE, GAN e diffusione. La generazione accetterà sia una classe singola sia una miscela, per esempio 70% gatto e 30% uccello.

| Percorso | Contenuto |
| --- | --- |
| `src/stl10_genai/` | Codice Python del progetto |
| `slurm/check_stl10.sbatch` | Job di verifica del dataset e della GPU |
| `pyproject.toml` | Metadati del pacchetto e dipendenze Python |

Il codice dei tre modelli andrà in `src/stl10_genai/models/`, con pipeline dati e codifica delle classi condivise. Le configurazioni dei singoli esperimenti andranno in `configs/`. Dataset, log e checkpoint restano sul filesystem di lavoro. Per la consegna si preparerà una cartella con codice, configurazioni e pesi per la generazione sul computer dell’esame.

## Prima verifica sul cluster UNISA

Dalla radice della repository, imposta `HPC_ENV_PREFIX` al percorso del tuo ambiente Conda condiviso con PyTorch e torchvision e `STL10_ROOT` alla cartella che contiene `stl10_binary`. Imposta account, partizione e QoS in base all’allocazione assegnata al progetto.

```bash
export HPC_ENV_PREFIX="/percorso/conda_envs/genai_stl10"
export STL10_ROOT="/percorso/STL10"
STL10_SLURM_ACCOUNT="ACCOUNT_ASSEGNATO"
STL10_SLURM_PARTITION="PARTIZIONE_ASSEGNATA"
STL10_SLURM_QOS="QOS_ASSEGNATA"
STL10_SLURM_GRES="gpu:h100:1"

mkdir -p logs
sbatch --account="$STL10_SLURM_ACCOUNT" \
  --partition="$STL10_SLURM_PARTITION" --qos="$STL10_SLURM_QOS" \
  --gres="$STL10_SLURM_GRES" --output="logs/check_%j.out" \
  slurm/check_stl10.sbatch
```

Il log `logs/check_<JOB_ID>.out` riporta le versioni di PyTorch e torchvision, il nome della GPU e le dimensioni dei due split. I valori attesi sono 5.000 immagini di training e 8.000 immagini di test, tutte a 96×96.
