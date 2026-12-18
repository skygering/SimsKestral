# Load Python
module load python/3.11.14

# Activate SimsKestral
source ~/.venvs/simskestral-py31114/bin/activate

# Define Poetry command (uses the separate Poetry installation)
poetry() {
    "$HOME/.venvs/poetry-py31114/bin/poetry" "$@"
}

# Navigate to project
cd ~/SimsKestral