"""
Image Color Extraction with Automatic Downsampling:
This module provides functionality to extract dominant colors from images
with automatic downsampling for memory efficiency.
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans


def downsample_if_needed(image, max_pixels=4_000_000):
    """
    Downsample image if it exceeds the maximum pixel count.
    
    Args:
        image (numpy.ndarray): Input image
        max_pixels (int): Maximum allowed pixels (default: 4 million)
    
    Returns:
        tuple: (processed_image, was_downsampled, original_size, new_size)
    """
    height, width = image.shape[:2]
    current_pixels = width * height
    
    if current_pixels > max_pixels:
        # Calculate scale factor to reach target size
        scale = np.sqrt(max_pixels / current_pixels)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize using INTER_AREA (best for downsampling)
        downsampled = cv2.resize(
            image, 
            (new_width, new_height), 
            interpolation=cv2.INTER_AREA
        )
        
        return downsampled, True, (width, height), (new_width, new_height)
    
    return image, False, (width, height), (width, height)


def extract_dominant_colors(file, num_colors=5, max_pixels=4_000_000):
    """
    Extracts dominant colors from an image and returns their hex codes.

    Args:
        file (str): Path to the image file
        num_colors (int, optional): Number of dominant colors to extract. Defaults to 5.
        max_pixels (int, optional): Maximum pixels before downsampling. Defaults to 4M.

    Returns:
        dict: Dictionary containing:
            - colors: List of hex color codes
            - downsampled: Whether image was downsampled
            - original_size: Original image dimensions
            - processed_size: Processed image dimensions

    Raises:
        FileNotFoundError: If the image file cannot be found
        ValueError: If the image cannot be processed
    """
    try:
        # Read the image
        image = cv2.imread(file)
        if image is None:
            raise FileNotFoundError(f"Image not found at {file}")

        # Convert BGR to RGB (OpenCV uses BGR by default)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Downsample if needed
        image, was_downsampled, original_size, processed_size = downsample_if_needed(
            image, max_pixels
        )

        # Reshape image to be a list of pixels
        pixels = image.reshape(-1, 3)

        # Apply KMeans clustering
        model = KMeans(n_clusters=num_colors, random_state=42, algorithm="elkan")
        model.fit(pixels)

        # Get the centroids
        centroids = model.cluster_centers_

        # Convert RGB values to hex codes
        hex_colors = []
        for centroid in centroids:
            hex_colors.append(rgb_to_hex(np.round(centroid).astype(int)))

        return {
            "colors": hex_colors,
            "downsampled": was_downsampled,
            "original_size": original_size,
            "processed_size": processed_size
        }

    except Exception as e:
        raise ValueError(f"Error processing image: {str(e)}")


def color_palette_from_buffer(contents, num_colors=5, max_pixels=4_000_000):
    """
    Extracts dominant colors from an image buffer and returns their hex codes.

    Args:
        contents: Buffer content of the image
        num_colors (int, optional): Number of dominant colors to extract. Defaults to 5.
        max_pixels (int, optional): Maximum pixels before downsampling. Defaults to 4M.

    Returns:
        dict: Dictionary containing:
            - colors: List of hex color codes
            - downsampled: Whether image was downsampled
            - original_size: Original image dimensions
            - processed_size: Processed image dimensions

    Raises:
        ValueError: If the image cannot be processed
    """
    try:
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Downsample if needed
        image, was_downsampled, original_size, processed_size = downsample_if_needed(
            image, max_pixels
        )

        # Reshape image to be a list of pixels
        pixels = image.reshape(-1, 3)

        # Apply KMeans clustering
        model = KMeans(n_clusters=num_colors, random_state=42, algorithm="elkan")
        model.fit(pixels)

        # Get the centroids
        centroids = model.cluster_centers_

        # Convert RGB values to hex codes
        hex_colors = []
        for centroid in centroids:
            hex_colors.append(rgb_to_hex(np.round(centroid).astype(int)))

        return {
            "colors": hex_colors,
            "downsampled": was_downsampled,
            "original_size": original_size,
            "processed_size": processed_size
        }

    except Exception as e:
        raise ValueError(f"Error processing image: {str(e)}")


def rgb_to_hex(rgb):
    """
    Converts an RGB color tuple to hexadecimal representation.

    Args:
        rgb (array-like): RGB color values

    Returns:
        str: Hexadecimal color code
    """
    r, g, b = rgb
    hex_r = hex(r)[2:].zfill(2)
    hex_g = hex(g)[2:].zfill(2)
    hex_b = hex(b)[2:].zfill(2)
    return "#" + hex_r + hex_g + hex_b


if __name__ == "__main__":
    # Example usage
    file = input("Enter the path to the image: ")
    num_colors = 5
    try:
        result = extract_dominant_colors(file, num_colors)
        print("Dominant colors:", result["colors"])
        print(f"Original size: {result['original_size']}")
        print(f"Processed size: {result['processed_size']}")
        print(f"Downsampled: {result['downsampled']}")
    except Exception as e:
        print(f"Error: {e}")