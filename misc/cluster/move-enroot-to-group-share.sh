#!/bin/bash

# Set the new Enroot storage location
NEW_ENROOT_PATH="/hpi/fs00/share/fg-herbrich/lora-bp/.cache/$USER/enroot"

# Default Enroot directory
DEFAULT_ENROOT_PATH="$HOME/.local/share/enroot"

# Step 1: Ensure the new location exists
echo "Ensuring target directory exists: $NEW_ENROOT_PATH"
mkdir -p "$NEW_ENROOT_PATH"

# Step 2: Move existing Enroot data (if any)
if [ -d "$DEFAULT_ENROOT_PATH" ]; then
    echo "Moving existing Enroot data to $NEW_ENROOT_PATH..."
    mv "$DEFAULT_ENROOT_PATH"/* "$NEW_ENROOT_PATH" 2>/dev/null || true
    echo "Backup old directory (just in case)..."
    mv "$DEFAULT_ENROOT_PATH" "$DEFAULT_ENROOT_PATH.bak_$(date +%Y%m%d%H%M%S)"
else
    echo "No existing Enroot data found. Proceeding with symlink setup."
fi

# Step 3: Remove old directory (if still there)
if [ -d "$DEFAULT_ENROOT_PATH" ]; then
    echo "Removing old Enroot directory..."
    rm -rf "$DEFAULT_ENROOT_PATH"
fi

# Step 4: Create the symbolic link
echo "Creating symbolic link from $DEFAULT_ENROOT_PATH -> $NEW_ENROOT_PATH"
ln -s "$NEW_ENROOT_PATH" "$DEFAULT_ENROOT_PATH"

# Step 5: Verify the setup
echo "Verifying setup..."
if [ -L "$DEFAULT_ENROOT_PATH" ]; then
    echo "Success: ~/.local/share/enroot is now a symlink to $NEW_ENROOT_PATH"
    ls -l "$DEFAULT_ENROOT_PATH"
else
    echo "Error: Failed to create symlink. Check permissions and try manually."
    exit 1
fi

echo "Done!"
