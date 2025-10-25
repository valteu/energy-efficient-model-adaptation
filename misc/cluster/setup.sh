#!/bin/bash

# --------------------------------------------------------------------------------
# This script is used to set up the lora-bp repository on a Cluster
# - Create the Enroot configuration directory and credentials file
# - Configure Git credentials
# - Create the lora-bp directory
# - Clone the lora-bp repository and move it to the specified directory name
# - Add the public SSH key to the authorized keys
# - Create a symlink for enroot-start.sh
# --------------------------------------------------------------------------------

# Exit script on any error
set -e

# Check if the required arguments are provided
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <GITHUB_USERNAME> <GITHUB_TOKEN> <PUBLIC_SSH_KEY>"
    exit 1
fi

# Read arguments
GITHUB_USERNAME=$1
GITHUB_TOKEN=$2
PUBLIC_SSH_KEY=$3

# Define paths
ENROOT_CONFIG_DIR="$HOME/.config/enroot"
ENROOT_CREDENTIALS_FILE="$ENROOT_CONFIG_DIR/.credentials"
GIT_CREDENTIALS_FILE="$HOME/.git-credentials"
LOBA_BP_DIR="$HOME/lora-bp"
REPO_URL="https://github.com/HPI-Artificial-Intelligence-Teaching/lora-bp.git"
CLONED_REPO_NAME="repo"
SSH_DIR="$HOME/.ssh"
AUTHORIZED_KEYS_FILE="$SSH_DIR/authorized_keys"
ENROOT_START_SCRIPT_NAME="enroot-start.sh"

# Step 1: Ensure the lora-bp directory does not already exist
if [ -d "$LOBA_BP_DIR" ]; then
    echo "Error: The directory '$LOBA_BP_DIR' already exists. Please remove/rename it before running this script."
    exit 1
fi

# Step 2: Create enroot config directory and credentials file if not already created
echo "-----------------------------"
echo "Step 1: Configuring Enroot"
echo "-----------------------------"
if [ ! -d "$ENROOT_CONFIG_DIR" ]; then
    mkdir -p "$ENROOT_CONFIG_DIR"
    echo "Created directory: $ENROOT_CONFIG_DIR"
fi

if [ ! -f "$ENROOT_CREDENTIALS_FILE" ]; then
    echo "machine ghcr.io login $GITHUB_USERNAME password $GITHUB_TOKEN" > "$ENROOT_CREDENTIALS_FILE"
    echo "Created Enroot credentials file: $ENROOT_CREDENTIALS_FILE"
else
    echo "Enroot credentials file already exists: $ENROOT_CREDENTIALS_FILE"
fi

# Step 3: Configure Git credentials
echo "-----------------------------"
echo "Step 2: Configuring Git Credentials"
echo "-----------------------------"
if [ ! -f "$GIT_CREDENTIALS_FILE" ]; then
    git config --global credential.helper store
    echo "https://$GITHUB_USERNAME:$GITHUB_TOKEN@github.com" > "$GIT_CREDENTIALS_FILE"
    echo "Created Git credentials file: $GIT_CREDENTIALS_FILE"
else
    echo "Git credentials file already exists: $GIT_CREDENTIALS_FILE"
fi

# Step 4: Create lora-bp directory
echo "-----------------------------"
echo "Step 3: Setting Up lora-bp Directory"
echo "-----------------------------"
mkdir -p "$LOBA_BP_DIR"
echo "Created directory: $LOBA_BP_DIR"
cd "$LOBA_BP_DIR"

# Step 5: Clone repository and move it to the specified directory name
echo "-----------------------------"
echo "Step 4: Cloning Repository"
echo "-----------------------------"
git clone "$REPO_URL" "lora-bp"
mv "lora-bp" "$CLONED_REPO_NAME"
echo "Repository cloned and moved to '$CLONED_REPO_NAME' directory"
echo "The cloned repository can be found at: $LOBA_BP_DIR/$CLONED_REPO_NAME"

# Step 6: Add public SSH key to authorized keys
echo "-----------------------------"
echo "Step 5: Adding SSH Key"
echo "-----------------------------"
if [ ! -d "$SSH_DIR" ]; then
    mkdir -p "$SSH_DIR"
    chmod 700 "$SSH_DIR"
    echo "Created SSH directory: $SSH_DIR"
fi

if [ ! -f "$AUTHORIZED_KEYS_FILE" ]; then
    touch "$AUTHORIZED_KEYS_FILE"
    chmod 600 "$AUTHORIZED_KEYS_FILE"
    echo "Created authorized_keys file: $AUTHORIZED_KEYS_FILE"
fi

grep -qxF "$PUBLIC_SSH_KEY" "$AUTHORIZED_KEYS_FILE" || echo "$PUBLIC_SSH_KEY" >> "$AUTHORIZED_KEYS_FILE"
echo "Added public SSH key to authorized_keys."
echo "The updated authorized_keys file can be found at: $AUTHORIZED_KEYS_FILE"

# Step 7: Create a symlink for enroot-start.sh
echo "-----------------------------"
echo "Step 6: Creating Symlink"
echo "-----------------------------"
SYMLINK_PATH="$LOBA_BP_DIR/$ENROOT_START_SCRIPT_NAME"
TARGET_PATH="$LOBA_BP_DIR/$CLONED_REPO_NAME/misc/cluster/$ENROOT_START_SCRIPT_NAME"
ln -s "$TARGET_PATH" "$SYMLINK_PATH"
chmod +x "$SYMLINK_PATH"
echo "Created symlink: $SYMLINK_PATH -> $TARGET_PATH and made it executable"
echo "The symlink can be found at: $SYMLINK_PATH"

# Final message
echo "-----------------------------"
echo "Setup Completed Successfully."
echo ""
echo "1. You can now SSH into the cluster using the provided ssh key."
echo "2. All project relevant files are located in the directory: '$LOBA_BP_DIR'"
echo "3. You can now run '$LOBA_BP_DIR/$ENROOT_START_SCRIPT_NAME' to start the Enroot container."
echo "-----------------------------"
