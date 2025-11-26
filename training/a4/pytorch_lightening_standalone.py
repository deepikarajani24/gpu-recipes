'''
# 1. Create a new virtual environment named 'gcs_test_env'
echo "--- Creating new virtual environment: gcs_test_env ---"
python3 -m venv gcs_test_env

# 2. Activate the environment
echo "--- Activating environment ---"
source gcs_test_env/bin/activate

# 3. Upgrade pip to ensure smooth installation
echo "--- Upgrading pip ---"
pip install --upgrade pip

# 4. Install PyTorch (CPU version is fine for just verifying GCS, 
#    but we default to standard to auto-detect CUDA if available)
echo "--- Installing PyTorch ---"
pip install torch torchvision

# 5. Install PyTorch Lightning and TensorBoard
echo "--- Installing Lightning and Tensorboard ---"
pip install lightning tensorboard

# 6. Install GCSFS (CRITICAL for gs:// support)
#    We also install 'fsspec' explicitly to ensure compatibility
echo "--- Installing Google Cloud Storage libraries ---"
pip install gcsfs fsspec google-auth
'''

'''This script can be run locally.
It simulates pytorch lightening dummy training but configures the logs and checkpoints to be written to Google Cloud Storage (GCS) using gcsfs.''' 

import os
import torch
import logging
import fsspec
from torch.utils.data import DataLoader, Dataset
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint

# 1. Define a dummy dataset
class RandomDataset(Dataset):
    def __init__(self, size=100, length=10):
        self.len = size
        self.data = torch.randn(size, length)

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return self.len

# 2. Define a dummy model
class BoringModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(10, 2)

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        loss = self(batch).sum()
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.layer.parameters(), lr=0.1)

def main():
    print("--- STARTING GCS VERIFICATION ---")

    # ---------------------------------------------------------
    # DEBUGGING: ENABLE GCSFS LOGGING
    # ---------------------------------------------------------
    # Configure basic logging to output to console
    logging.basicConfig(format='%(levelname)s:%(name)s:%(message)s')
    
    # Get the specific logger for gcsfs and set it to DEBUG
    # This will show every request made to GCS
    gcs_logger = logging.getLogger("gcsfs")
    gcs_logger.setLevel(logging.DEBUG)
    
    # Also check fsspec
    logging.getLogger("fsspec").setLevel(logging.DEBUG)

    # ---------------------------------------------------------
    # VERIFICATION: CHECK FILESYSTEM IMPLEMENTATION
    # ---------------------------------------------------------
    try:
        fs = fsspec.filesystem("gs")
        print(f"\n[SYSTEM CHECK] fsspec 'gs' backend class: {type(fs)}")
        print(f"[SYSTEM CHECK] If this says 'gcsfs.core.GCSFileSystem', you are using gcsfs.\n")
    except Exception as e:
        print(f"[SYSTEM CHECK] Failed to load GS filesystem: {e}")

    
    # ---------------------------------------------------------
    # CONFIGURATION
    # ---------------------------------------------------------
    BUCKET_ROOT = "gs://checkpoint-us-central1"
    JOB_NAME = "pure_lightning_test"
    
    # define specific paths
    log_dir = f"{BUCKET_ROOT}/logs"
    ckpt_dir = f"{BUCKET_ROOT}/checkpoints"

    print(f"Target Log Dir: {log_dir}")
    print(f"Target Ckpt Dir: {ckpt_dir}")

    # 3. Configure Logger to GCS
    # This verifies if TensorBoard can write events to GCS
    logger = TensorBoardLogger(
        save_dir=log_dir,
        name=JOB_NAME,
        version="version_0"
    )

    # 4. Configure Checkpoint to GCS
    # This verifies if ModelCheckpoint can write .ckpt files to GCS
    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="test-model-{epoch:02d}-{step:02d}",
        save_top_k=1,
        monitor="train_loss",
        mode="min",
        every_n_train_steps=1 # Save quickly to test immediately
    )

    # 5. Initialize Trainer
    # We explicitly do NOT set default_root_dir to avoid ambiguity
    trainer = pl.Trainer(
        max_epochs=1,
        limit_train_batches=5, # Run only 5 batches for speed
        logger=logger,
        callbacks=[checkpoint_callback],
        enable_checkpointing=True,
        accelerator="auto",
        devices=1
    )

    # 6. Run Training
    model = BoringModel()
    train_loader = DataLoader(RandomDataset(), batch_size=2)
    
    print("\n--- STARTING TRAINING ---")
    trainer.fit(model, train_loader)
    print("--- TRAINING FINISHED ---")

if __name__ == "__main__":
    main()