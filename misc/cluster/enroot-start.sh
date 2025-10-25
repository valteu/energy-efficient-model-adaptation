#!/bin/bash

# Default values for arguments
DEFAULT_REGISTRY="ghcr.io"
DEFAULT_SSH_PORT="10022"
INTERACTIVE_PORT_SELECTION=false  # Default to no interactive port selection
INTERACTIVE_IMAGE_SELECTION=false  # Default to no interactive image selection
ROOT_ACCESS=false                 # Default: do not add --root
USE_GROUP_SHARE=true

# Display usage information
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo
    echo "Options:"
    echo "  -r, --registry REGISTRY      Docker registry to use (default: $DEFAULT_REGISTRY)"
    echo "  -i, --image IMAGE            Docker image to import (default: $DEFAULT_IMAGE)"
    echo "  -t, --tag TAG                Tag of the Docker image (default: $DEFAULT_TAG)"
    echo "  -p, --port PORT              SSH port to use (default: $DEFAULT_SSH_PORT)"
    echo "  -g, --group-share           Enable group share mounting (default: disabled)"
    echo "  -x, --interactive-port       Enable interactive SSH port selection (default: disabled)"
    echo "  -y, --interactive-image      Enable interactive image selection (default: disabled)"
    echo "      --root                 Enable root mode for enroot start (default: disabled)"
    echo "  -h, --help                   Show this help message"
    echo
    echo "Example:"
    echo "  $0 -r ghcr.io -i custom-image -t latest -p 10023 -x --root"
    exit 0
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        -r|--registry)
            REGISTRY="$2"
            shift 2
            ;;
        -i|--image)
            IMAGE="$2"
            shift 2
            ;;
        -t|--tag)
            TAG="$2"
            shift 2
            ;;
        -p|--port)
            SSH_PORT="$2"
            shift 2
            ;;
        -x|--interactive-port)
            INTERACTIVE_PORT_SELECTION=true
            shift
            ;;
        -y|--interactive-image)
            INTERACTIVE_IMAGE_SELECTION=true
            shift
            ;;
        -g | --group-share)
            USE_GROUP_SHARE=true
            shift
            ;;
        --root)
            ROOT_ACCESS=true
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Get the full path of the script
SCRIPT_PATH="$(realpath "$0")"
# Get the directory containing the script
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"

declare -A IMAGE_TAGS
IMAGE_TAGS=(
    ["hpi-artificial-intelligence-teaching/lora-bp-base-cuda"]="cuda-12.2"
    ["hpi-artificial-intelligence-teaching/lora-bp-base-cuda-v2"]="cuda-12.2"
    ["hpi-artificial-intelligence-teaching/lora-bp-base-cuda-v4"]="cuda-12.8"
)

AVAILABLE_IMAGES=("${!IMAGE_TAGS[@]}")
DEFAULT_IMAGE="hpi-artificial-intelligence-teaching/lora-bp-base-cuda-v4"
DEFAULT_TAG="cuda-12.8"

if [[ "$INTERACTIVE_IMAGE_SELECTION" == true ]]; then
echo "Please select a Docker image and tag:"
    PS3="Select an option: "
    options=()
    for img in "${AVAILABLE_IMAGES[@]}"; do
        for tag in ${IMAGE_TAGS[$img]}; do
            options+=("$img:$tag")
        done
    done
    
    select option in "${options[@]}"; do
        if [ -n "$option" ]; then
            IMAGE="${option%:*}"
            TAG="${option#*:}"
            break
        else
            echo "Invalid selection. Please try again."
        fi
    done
fi


# Use default values if options are not provided
REGISTRY=${REGISTRY:-$DEFAULT_REGISTRY}
IMAGE=${IMAGE:-$DEFAULT_IMAGE}
TAG=${TAG:-$DEFAULT_TAG}


# Interactive port selection if the flag -x/--interactive-port is set
if [[ -z "$SSH_PORT" && "$INTERACTIVE_PORT_SELECTION" == true ]]; then
    echo "Please select an SSH port:"
    select port_option in "10022" "10023" "10024"; do
        case $port_option in
            10022|10023|10024)
                SSH_PORT=$port_option
                break
                ;;
            *)
                echo "Invalid selection. Please try again."
                ;;
        esac
    done
fi

# Validate arguments
if [[ -z "$REGISTRY" || -z "$IMAGE" || -z "$TAG" ]]; then
    echo "Error: REGISTRY, IMAGE, and TAG cannot be empty."
    usage
fi

# Main script logic
export SSH_PORT=${SSH_PORT:-$DEFAULT_SSH_PORT}
FULL_IMAGE="$REGISTRY/$IMAGE"

echo "Using Registry: $REGISTRY"
echo "Using Image: $IMAGE"
echo "Using Tag: $TAG"
echo "Using SSH Port: $SSH_PORT"

echo "Pulling Docker image: $FULL_IMAGE:$TAG"

SQSH_FILE="$(basename $IMAGE)+$TAG.sqsh"
CONTAINER_NAME="$(basename $IMAGE)+$TAG.container"

export ENROOT_DATA_PATH=$HOME/.local/share/enroot/

# Execute commands without checks
enroot import -o $SQSH_FILE docker://$FULL_IMAGE:$TAG
enroot create --name $CONTAINER_NAME $SQSH_FILE


export USE_GROUP_SHARE
# WARNING: --root cannot be used when starting sshd
if [[ "$ROOT_ACCESS" == true ]]; then
    enroot start --rw --root -c "$SCRIPT_DIR/enroot-config.sh" -m "$HOME:/root" $CONTAINER_NAME
else
    enroot start --rw -c "$SCRIPT_DIR/enroot-config.sh" -m "$HOME:/root" $CONTAINER_NAME
fi
