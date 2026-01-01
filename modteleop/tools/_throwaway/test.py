import os
import cv2
import pickle
import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# Directories and file paths
base_dir = '//data/250801_debug/train/'
output_video = 'video_with_visualization.mp4'
fps = 20

# Collect and sort pkl files
pkl_files = []
for folder_name in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder_name)
    if os.path.isdir(folder_path):
        # Collect .pkl files (adjust if they have different extensions)
        these_pkl_files = [os.path.join(folder_path, f)
                           for f in os.listdir(folder_path) if
                           f.endswith('.pkl')]
        these_pkl_files = natsorted(these_pkl_files)
        pkl_files.extend(these_pkl_files)

# Check if there are files to process
if not pkl_files:
    print("No pickle files found.")
    exit()

# Read the first pkl to get dimensions
with open(pkl_files[0], 'rb') as f:
    data = pickle.load(f)
    # The "head_image" and "right_wrist_image" should both be 3D arrays [H, W, 3]
    first_image = data['head_image']
height, width, _ = first_image.shape
vis_height = 2 * height
vis_width = width + 1200  # Extra space for our combined visualization

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_video, fourcc, fps,
                               (vis_width, vis_height))


def create_visualization(data, frame_index):
    """
    Creates a single visualization image (RGB array) that includes:
      - Head color image
      - Wrist color image
      - Head depth
      - Wrist depth
      - Actions bar chart
      - States line plot
      - Hand states bar chart
      - Hand touch heatmap
    """
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))  # 2 rows × 4 columns
    fig.suptitle(f"Frame: {frame_index}", fontsize=12)

    # 1) Head color image
    # Convert BGR -> RGB because OpenCV images are BGR, but Matplotlib expects RGB
    left_wrist_image = data['left_wrist_image']
    axes[0, 0].imshow(left_wrist_image)
    axes[0, 0].set_title('Left Wrist')
    axes[0, 0].axis('off')

    # 2) Wrist color image
    wrist_color_rgb = data['right_wrist_image']
    axes[0, 1].imshow(wrist_color_rgb)
    axes[0, 1].set_title('Right Image')
    axes[0, 1].axis('off')

    # 3) Actions (26-dim) - Bar chart
    axes[0, 2].bar(range(len(data['actions'])), data['actions'], color='blue')
    axes[0, 2].set_title('Actions')
    axes[0, 2].set_ylim(-1, 1)

    # 4) States (32-dim) - Line plot
    axes[0, 3].plot(data['states'], color='orange')
    axes[0, 3].set_title('States')
    axes[0, 3].set_ylim(-1, 1)

    # 5) Head depth
    # If head_depth is a 2D array, you can use a nice colormap
    axes[1, 0].imshow(data['left_wrist_depth'], cmap='viridis')
    axes[1, 0].set_title('Left Wrist Depth')
    axes[1, 0].axis('off')

    # 6) Wrist depth
    axes[1, 1].imshow(data['right_wrist_depth'], cmap='viridis')
    axes[1, 1].set_title('Right Wrist Depth')
    axes[1, 1].axis('off')

    # 7) Hand states (12-dim) - Bar chart
    data['hand_states'][5] *= -1
    data['hand_states'][11] *= -1
    axes[1, 2].bar(range(len(data['hand_states'])), data['hand_states'],
                   color='green')
    axes[1, 2].set_title('Hand States')
    axes[1, 2].set_ylim(0, 120)

    # 8) Hand touch (30-dim) - Heatmap
    # Adjust reshape if needed for your data shape
    hand_touch = np.array(data['hand_touch']).reshape(6, 10)  # Or (5, 6), (5, 12), etc.
    axes[1, 3].imshow(hand_touch, cmap='hot', interpolation='nearest', aspect='auto')
    axes[1, 3].set_title('Hand Touch')

    plt.tight_layout()
    canvas = FigureCanvas(fig)
    canvas.draw()

    # Convert the plot to a NumPy array (RGB)
    plot_image = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
    plot_image = plot_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)

    return plot_image


# Process each frame
for i, pkl_file in enumerate(pkl_files):
    print(f"{i} / {len(pkl_files)}")
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)

    if 'head_image' not in data or 'right_wrist_image' not in data:
        print(f"Missing head/wrist images in {pkl_file}, skipping...")
        continue

    image = data['head_image']  # Shape: (H, W, 3)
    depth = data['head_depth']  # Shape: (H, W)

    # Normalize depth to [0, 255] for visualization
    depth_normalized = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Convert depth to RGB by replicating channels
    depth_rgb = cv2.cvtColor(depth_normalized, cv2.COLOR_GRAY2RGB)  # Shape: (H, W, 3)

    # Vertically stack image and depth (both now 3D with shape: (H, W, 3))
    image = np.vstack((image, depth_rgb))

    # Create the combined visualization
    vis_image = create_visualization(data, i)

    # Resize the visualization to a fixed width (e.g. 800 px) so it stacks horizontally
    vis_image_resized = cv2.resize(vis_image, (1200, height * 2))

    # Combine the original head camera image with the visualizations side by side
    combined_frame = np.hstack((image, vis_image_resized))

    # Write to video
    video_writer.write(combined_frame)

# Release the video writer
video_writer.release()
print(f"Video with visualization created successfully: {output_video}")
