import cv2
import os
from natsort import natsorted

# Directory containing the folders with PNG files
base_dir = '//data/250801_debug/test/'
output_video = 'video_4x.mp4'
fps = 40  # Frames per second for the video

# Collect all PNG files from each folder in a sorted order
image_files = []
for folder_name in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder_name)
    if os.path.isdir(folder_path):
        png_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.jpg')]
        png_files = natsorted(png_files)  # Sort images naturally (numerical order)
        image_files.extend(png_files)

# Check if there are images to process
if not image_files:
    print("No jpg files found in the directories.")
    exit()

# Get the dimensions of the first image to set the video size
first_image = cv2.imread(image_files[0])
height, width, _ = first_image.shape

# Define the video writer with the output path, codec, fps, and frame size
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Iterate through all the collected images and add them to the video
for image_file in image_files:
    image = cv2.imread(image_file)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    video_writer.write(image_rgb)

# Release the video writer
video_writer.release()
print(f"Video created successfully as {output_video}")
