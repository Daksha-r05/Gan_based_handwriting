import os
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

# Set up paths
log_dir = './logs'
output_dir = './output'

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Read all tensorboard logs
def read_tensorboard_logs(log_dir):
    """Read all tensorboard event files and extract loss data"""
    loss_data = {
        'loss_G': {'steps': [], 'values': []},
        'loss_D/fake': {'steps': [], 'values': []},
        'loss_D/real': {'steps': [], 'values': []},
        'loss_R/fake': {'steps': [], 'values': []},
        'loss_R/real': {'steps': [], 'values': []},
    }
    
    # Get all event files in the log directory
    event_files = [f for f in os.listdir(log_dir) if f.startswith('events.out.tfevents')]
    
    for event_file in event_files:
        event_path = os.path.join(log_dir, event_file)
        try:
            ea = event_accumulator.EventAccumulator(event_path)
            ea.Reload()
            
            # Get available tags
            tags = ea.Tags()['scalars']
            
            # Extract data for each loss
            for tag in tags:
                if tag in loss_data:
                    events = ea.Scalars(tag)
                    for event in events:
                        loss_data[tag]['steps'].append(event.step)
                        loss_data[tag]['values'].append(event.value)
        except Exception as e:
            print(f"Error reading {event_file}: {e}")
            continue
    
    return loss_data

# Read the logs
print("Reading TensorBoard logs...")
loss_data = read_tensorboard_logs(log_dir)

# Calculate epochs from steps (approximate)
# Since we log at epoch * i, we need to estimate epochs
if loss_data['loss_G']['steps']:
    max_step = max(loss_data['loss_G']['steps'])
    # Estimate number of batches per epoch based on step distribution
    steps_per_epoch = np.median(np.diff(loss_data['loss_G']['steps'])) if len(loss_data['loss_G']['steps']) > 1 else 1
    
    # Convert steps to epochs for visualization
    g_epochs = [s / max_step * len(loss_data['loss_G']['values']) for s in loss_data['loss_G']['steps']]
    d_fake_epochs = [s / max_step * len(loss_data['loss_D/fake']['values']) for s in loss_data['loss_D/fake']['steps']]
    d_real_epochs = [s / max_step * len(loss_data['loss_D/real']['values']) for s in loss_data['loss_D/real']['steps']]
    
    # Alternative: Just use sequential numbering as epochs
    g_epochs = list(range(1, len(loss_data['loss_G']['values']) + 1))
    d_epochs = list(range(1, len(loss_data['loss_D/fake']['values']) + 1))
else:
    print("No data found in TensorBoard logs!")
    exit(1)

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Plot Generator Loss
ax1.plot(g_epochs, loss_data['loss_G']['values'], 'b-', linewidth=2, label='Generator Loss')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss', fontsize=12)
ax1.set_title('Generator Loss vs Epochs', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot Discriminator Loss (Real + Fake)
if loss_data['loss_D/fake']['values'] and loss_data['loss_D/real']['values']:
    # Calculate total D loss
    d_total = [f + r for f, r in zip(loss_data['loss_D/fake']['values'], loss_data['loss_D/real']['values'])]
    ax2.plot(d_epochs, d_total, 'r-', linewidth=2, label='Total Discriminator Loss')
    ax2.plot(d_epochs, loss_data['loss_D/fake']['values'], 'orange', linestyle='--', alpha=0.7, label='D Loss (Fake)')
    ax2.plot(d_epochs, loss_data['loss_D/real']['values'], 'purple', linestyle='--', alpha=0.7, label='D Loss (Real)')
else:
    print("Warning: Discriminator loss data incomplete")

ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Loss', fontsize=12)
ax2.set_title('Discriminator Loss vs Epochs', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/loss_plots.png', dpi=300, bbox_inches='tight')
print(f"\nPlot saved to {output_dir}/loss_plots.png")

# Create individual plots as well
# Generator Loss only
plt.figure(figsize=(10, 6))
plt.plot(g_epochs, loss_data['loss_G']['values'], 'b-', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Generator Loss', fontsize=12)
plt.title('Generator Loss vs Epochs', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/generator_loss.png', dpi=300, bbox_inches='tight')
print(f"Generator plot saved to {output_dir}/generator_loss.png")

# Discriminator Loss only
plt.figure(figsize=(10, 6))
if loss_data['loss_D/fake']['values'] and loss_data['loss_D/real']['values']:
    d_total = [f + r for f, r in zip(loss_data['loss_D/fake']['values'], loss_data['loss_D/real']['values'])]
    plt.plot(d_epochs, d_total, 'r-', linewidth=2, label='Total')
    plt.plot(d_epochs, loss_data['loss_D/fake']['values'], 'orange', linestyle='--', alpha=0.7, label='Fake')
    plt.plot(d_epochs, loss_data['loss_D/real']['values'], 'purple', linestyle='--', alpha=0.7, label='Real')
    plt.legend()
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Discriminator Loss', fontsize=12)
plt.title('Discriminator Loss vs Epochs', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/discriminator_loss.png', dpi=300, bbox_inches='tight')
print(f"Discriminator plot saved to {output_dir}/discriminator_loss.png")

# Print summary statistics
print("\n" + "="*50)
print("LOSS SUMMARY STATISTICS")
print("="*50)
if loss_data['loss_G']['values']:
    print(f"\nGenerator Loss:")
    print(f"  Initial: {loss_data['loss_G']['values'][0]:.4f}")
    print(f"  Final:   {loss_data['loss_G']['values'][-1]:.4f}")
    print(f"  Min:     {min(loss_data['loss_G']['values']):.4f}")
    print(f"  Max:     {max(loss_data['loss_G']['values']):.4f}")
    print(f"  Mean:    {np.mean(loss_data['loss_G']['values']):.4f}")

if loss_data['loss_D/fake']['values'] and loss_data['loss_D/real']['values']:
    d_total = [f + r for f, r in zip(loss_data['loss_D/fake']['values'], loss_data['loss_D/real']['values'])]
    print(f"\nDiscriminator Loss (Total):")
    print(f"  Initial: {d_total[0]:.4f}")
    print(f"  Final:   {d_total[-1]:.4f}")
    print(f"  Min:     {min(d_total):.4f}")
    print(f"  Max:     {max(d_total):.4f}")
    print(f"  Mean:    {np.mean(d_total):.4f}")

print("\n" + "="*50)
print(f"Total epochs trained: {len(loss_data['loss_G']['values'])}")
print("="*50)

plt.show()
