import streamlit as st
import cv2
import numpy as np
import os
from rfdetr import RFDETRLarge
import io
from PIL import ImageOps,ImageEnhance,Image as PILImage
import json
from pathlib import Path
from collections import Counter
import joblib
from glob import glob
import vertexai
from skimage.color import deltaE_ciede2000, rgb2lab,lab2rgb
from sklearn.metrics.pairwise import cosine_similarity
from vertexai.vision_models import Image, MultiModalEmbeddingModel
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy import stats
import matplotlib.pyplot as plt

vertexai.init(project="53426786006", location="asia-southeast1")
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = "multimodalembedding/vertex1.json"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def load_image(image_file):
    image = PILImage.open(image_file)
    return np.array(image)

def get_vertex_embeddings(image_path):
    
    model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")
    image = Image.load_from_file(image_path)
    embeddings = model.get_embeddings(image=image, dimension=512)
    print(embeddings.image_embedding)
   
    return embeddings.image_embedding

def infer_image_rfdetr(img, model, confidence=0.5):
    """
    Run inference using RFDETR model and return predictions
    """
    # Convert numpy array to PIL Image if needed
    if isinstance(img, np.ndarray):
        img = PILImage.fromarray(img)
    
    # Run prediction
    predictions = model.predict(img, threshold=confidence, iou_threshold=0.5).with_nms(threshold=0.5)
    
    # Convert predictions to format similar to YOLO's JSON output
    crop_list = []
    for i in range(len(predictions.class_id)):
        bbox = predictions.xyxy[i]
        crop_data = {
            'name': get_class_name(predictions.class_id[i]),
            'class': int(predictions.class_id[i]),
            'confidence': float(predictions.confidence[i]),
            'box': {
                'x1': float(bbox[0]),
                'y1': float(bbox[1]),
                'x2': float(bbox[2]),
                'y2': float(bbox[3])
            }
        }
        crop_list.append(crop_data)
    
    return np.array(img), crop_list, np.array(img)

def get_class_name(class_id):
    """
    Map RFDETR class IDs to cabinet types
    """
    # Class mapping based on your RFDETR CLASS_NAMES
    cabinet_mapping = {
        # Base cabinets
        22: "cabinet.base.door",        # cabinet.base.corner.door.90
        23: "cabinet.base.door",        # cabinet.base.corner.door.blind
        24: "cabinet.base.door",        # cabinet.base.corner.door.diagonal
        25: "cabinet.base.door",        # cabinet.base.standard.door
        26: "cabinet.base.door",        # cabinet.base.standard.doorDrawer
        27: "cabinet.base.door",        # cabinet.base.standard.drawer
        #28: "cabinet.base.door",        # cabinet.base.standard.open
        29: "cabinet.base.door",        # cabinet.midBase.door
        
        # Tall cabinets
        30: "cabinet.tall.door",        # cabinet.tall.standard.door
        31: "cabinet.tall.door",        # cabinet.tall.standard.doorDrawer
        32: "cabinet.tall.door",        # cabinet.tall.standard.drawer
        #33: "cabinet.tall.door",        # cabinet.tall.standard.glassDoor
        #34: "cabinet.tall.door",        # cabinet.tall.standard.open
        
        # Wall cabinets
        35: "cabinet.wall.door",        # cabinet.wall.standard.door
        #36: "cabinet.wall.door",        # cabinet.wall.standard.glassDoor
        #37: "cabinet.wall.door",        # cabinet.wall.standard.open
    }
    
    return cabinet_mapping.get(class_id, f"class_{class_id}")

def extract_patch(image, patch_size=30, label=None):
    image = auto_white_balance(image)
    h, w, _ = image.shape
    half_patch = patch_size // 2

    if label == "cabinet.tall.door":
        # Take patch from 15 pixels down from the top
        cy = min(15 + half_patch, h - half_patch)  # Ensure patch stays within bounds
    else:
        # For other cabinets, take from center
        cy = h // 2

    cx = w // 2  # Always center horizontally

    return image[max(cy - half_patch, 0): min(cy + half_patch, h),
                 max(cx - half_patch, 0): min(cx + half_patch, w)]

def get_mode_rgb(median_colors):
    """Computes the mode (most common) RGB value from a list of colors."""
    if not median_colors:
        return (0, 0, 0)  # Default if no colors are found

    # Convert NumPy arrays to tuples before counting
    median_colors = [tuple(map(int, c)) for c in median_colors]

    # Count occurrences of each RGB tuple
    color_counts = Counter(median_colors)

    # Get the most common color
    dominant_rgb, _ = color_counts.most_common(1)[0]  

    return dominant_rgb

def get_median_color(image):
    pixels = image.reshape(-1, 3)  # Flatten the image into a list of pixels
    median_color = np.median(pixels, axis=0)  # Compute median per channel
    return median_color.astype(np.uint8) 

def get_mean_color(patch):
    # Compute mean along the height and width dimensions
    mean_rgb = np.mean(patch, axis=(0, 1))  
    return tuple(int(c) for c in mean_rgb)

def get_median_rgb(median_colors):
    """Computes the median RGB from a list of median RGB values."""
    if not median_colors:
        return (0, 0, 0)  # Default if no valid colors are found

    # Convert list to NumPy array for median calculation
    median_array = np.array(median_colors)

    # Compute the median for each channel
    median_rgb = np.median(median_array, axis=0)

    return tuple(map(int, median_rgb))

def lab_to_rgb_batch(lab_array):
    """Convert an array of LAB values back to RGB."""
    lab_array = np.array(lab_array, dtype=np.float32)  # Ensure float32
    lab_array = lab_array.reshape(-1, 1, 1, 3)  # Reshape for skimage
    
    # Normalize LAB: Skimage expects L in [0, 100] and A/B in [-128, 127]
    rgb_array = lab2rgb(lab_array)  # Convert to RGB (0-1)
    
    # Scale to 0-255 range
    rgb_array = (rgb_array * 255).astype(np.uint8).reshape(-1, 3)
    return rgb_array

def dynamic_adjust_hsv(image, gamma=0.6, saturation_factor=1.2):
    """
    Dynamically adjust both brightness and saturation in HSV color space.
    
    Parameters:
    - gamma: Controls brightness adjustment (lower = brighter)
    - saturation_factor: Controls saturation boost (>1 increases, <1 decreases)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    
    # Adjust brightness (Value) using gamma correction
    v_norm = v.astype(np.float32) / 255.0
    v_bright = np.power(v_norm, gamma) * 255.0
    v_bright = np.clip(v_bright, 0, 255).astype(np.uint8)
    
    # Adjust saturation - increase saturation more for pixels with higher brightness
    # This helps preserve colorfulness in the brightened areas
    s = s.astype(np.float32)
    s_adjusted = s * saturation_factor
    # Optional: Make saturation adjustment relative to brightness
    #s_adjusted = s * (1 + (v_bright/255.0) * (saturation_factor-1))
    s_adjusted = np.clip(s_adjusted, 0, 255).astype(np.uint8)
    
    # Merge back the channels
    hsv_adjusted = cv2.merge([h, s_adjusted, v_bright])
    adjusted_rgb = cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2RGB)
    return adjusted_rgb

def get_hsv_dominant_color(image, patch=None):
    """
    Get dominant color after HSV brightening with white correction
    """
    # Apply dynamic HSV brightening
    brightened = dynamic_adjust_hsv(image)
    
    # Extract the dominant color from brightened image
    pixels = brightened.reshape(-1, 3)
    median_color = np.median(pixels, axis=0)
    median_color = tuple(int(c) for c in median_color)
    
    # Apply white correction if patch is provided
    if patch is not None:
        median_color = correct_white_color(median_color, patch)
    
    return median_color

def extract_crops_by_type(image, num_crops_per_type=5):
    """
    Extract crops separately for Wall cabinets and Base+Tall cabinets
    """
    if image.shape[-1] == 4:  # If it has 4 channels (RGBA)
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    
    # Load RFDETR model
    cfg_model_path = r'checkpoint_best_total.pth'  # Update with your RFDETR model path
    model = RFDETRLarge(pretrain_weights=cfg_model_path)
    
    infer_result, crop_list, img_array = infer_image_rfdetr(image, model)
    
    CABINET_LABELS = {
        "wall": "cabinet.wall.door",
        "tall": "cabinet.tall.door",
        "base": "cabinet.base.door"
    }

    # Separate crops by type
    wall_cabinets = sorted(
        [crop for crop in crop_list if crop['name'] == CABINET_LABELS["wall"]],
        key=lambda x: x['confidence'], reverse=True
    )
    tall_cabinets = sorted(
        [crop for crop in crop_list if crop['name'] == CABINET_LABELS["tall"]],
        key=lambda x: x['confidence'], reverse=True
    )
    base_cabinets = sorted(
        [crop for crop in crop_list if crop['name'] == CABINET_LABELS["base"]],
        key=lambda x: x['confidence'], reverse=True
    )

    # Combine base and tall cabinets
    base_tall_cabinets = sorted(tall_cabinets + base_cabinets, key=lambda x: x['confidence'], reverse=True)

    # Extract top crops for each category
    wall_crops = []
    wall_labels = []
    base_tall_crops = []
    base_tall_labels = []

    # Wall cabinets (up to num_crops_per_type)
    for crop in wall_cabinets[:num_crops_per_type]:
        cropped_img = img_array[int(crop['box']['y1']):int(crop['box']['y2']), int(crop['box']['x1']):int(crop['box']['x2'])]
        wall_crops.append(cropped_img)
        wall_labels.append(crop['name'])

    # Base + Tall cabinets (up to num_crops_per_type)
    for crop in base_tall_cabinets[:num_crops_per_type]:
        cropped_img = img_array[int(crop['box']['y1']):int(crop['box']['y2']), int(crop['box']['x1']):int(crop['box']['x2'])]
        base_tall_crops.append(cropped_img)
        base_tall_labels.append(crop['name'])

    return wall_crops, wall_labels, base_tall_crops, base_tall_labels

def process_cabinet_type(crops, labels, cabinet_type, temp_crops_dir, svm_model, max_crops_style=3, max_crops_color=5):
    """
    Process crops with white balance and white detection
    """
    median_colors = []
    predictions = []
    
    st.subheader(f"{cabinet_type} Cabinets")
    
    if len(crops) > 0:
        num_rows = (max_crops_color + 2) // 3
        
        for row in range(num_rows):
            cols = st.columns(3)
            for col_idx in range(3):
                crop_idx = row * 3 + col_idx
                
                if crop_idx < len(crops) and crop_idx < max_crops_color:
                    crop = crops[crop_idx]
                    label = labels[crop_idx]
                    
                    with cols[col_idx]:
                        pil_crop = PILImage.fromarray(crop)
                        brightened_crop_np = np.array(pil_crop)
                        
                        st.image(brightened_crop_np, 
                                caption=f"{cabinet_type} Crop {crop_idx+1}: {label}", 
                                use_container_width=False, 
                                width=150)
                        
                        # Style prediction
                        if crop_idx < max_crops_style:
                            color_image = PILImage.fromarray(crop)
                            color_image_path = os.path.join(temp_crops_dir, f"{cabinet_type}_crop_{crop_idx}.jpg")
                            color_image.save(color_image_path)
                            embedding = get_vertex_embeddings(color_image_path)
                            embedding = np.array(embedding).reshape(1, -1) 
                            predicted_label = svm_model.predict(embedding)[0]
                            predictions.append(predicted_label)
                            st.caption(f"🎨 Style: Used for prediction")
                        else:
                            st.caption(f"🎨 Style: Color only")

                        # Extract patch with white balance
                        if label == "cabinet.tall.door":
                            patch = extract_patch(brightened_crop_np, label="cabinet.tall.door")
                        else:
                            patch = extract_patch(brightened_crop_np)

                        # Get dominant color with white correction
                        dominant_rgb = get_hsv_dominant_color(patch, patch=patch)

                        if not np.array_equal(dominant_rgb, np.array([0, 0, 0])):
                            median_colors.append(dominant_rgb)
                        
                        color_swatch = np.full((30, 50, 3), dominant_rgb, dtype=np.uint8)
                        st.image(color_swatch, caption=f"RGB: {dominant_rgb}", width=50)
                else:
                    with cols[col_idx]:
                        st.empty()
        
        st.markdown(f"**📊 {cabinet_type} Analysis Summary:**")
        st.write(f"• **Style Analysis:** {min(len(crops), max_crops_style)} crops used")
        st.write(f"• **Color Analysis:** {min(len(crops), max_crops_color)} crops used")
        st.write(f"• **Total Colors Extracted:** {len(median_colors)}")

    return median_colors, predictions

def auto_white_balance(image):
    """
    Apply automatic white balance to correct for warm/cool lighting
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Calculate average a and b values
    avg_a = np.average(a)
    avg_b = np.average(b)
    
    # Shift a and b channels to neutral (128 is neutral in LAB)
    a = a - ((avg_a - 128) * 0.2)  # 0.8 is the correction strength
    b = b - ((avg_b - 128) * 0.2)
    
    # Clip values to valid range
    a = np.clip(a, 0, 255).astype(np.uint8)
    b = np.clip(b, 0, 255).astype(np.uint8)
    
    # Merge back
    lab_balanced = cv2.merge([l, a, b])
    balanced_rgb = cv2.cvtColor(lab_balanced, cv2.COLOR_LAB2RGB)
    
    return balanced_rgb

def find_matching_images(dominant_lab, color_db, style_db, threshold=0.85):
    image_names = list(color_db.keys())
    lab_values=np.array([color_db[key] for key in image_names])
    rgb_values = lab_to_rgb_batch(lab_values)
   
    delta_e_values = np.array([deltaE_ciede2000(dominant_lab, lab) for lab in lab_values])
    similarity_scores = 1 - (delta_e_values / 100)
    matching_indices = np.where(similarity_scores >= threshold)[0]
    matching_images = [(image_names[i], delta_e_values[i], similarity_scores[i], rgb_values[i]) 
                       for i in matching_indices]
    matching_images = sorted(matching_images, key=lambda x: x[1])  # Sort by deltaE (ascending)
    
    # Check if we need to adjust threshold
    if len(matching_images) <= 2:
        sorted_color_dict_list = [
            {"image": img, "deltaE": delta_e, "similarity": sim, "rgb": rgb}
            for img, delta_e, sim, rgb in sorted(zip(image_names, delta_e_values, similarity_scores, rgb_values), 
                                                key=lambda x: x[1])
        ]
        
        best_deltaE = matching_images[-1][1] if matching_images else sorted_color_dict_list[0]["deltaE"]
        
        expanded_matches = [
            {"image": x["image"], "deltaE": x["deltaE"], "similarity": x["similarity"], "rgb": x["rgb"]}
            for x in sorted_color_dict_list
            if x["deltaE"] <= best_deltaE * 1.2
        ]
        
        matching_images = [(x["image"], x["deltaE"], x["similarity"], x["rgb"]) 
                          for x in expanded_matches]
    
    return matching_images[:-1] if matching_images else []

def get_style(image_name, style_mapping):
    try:
        filename_without_ext = os.path.basename(image_name).replace(".png", "").replace(".jpg", "")  
        filename_parts = filename_without_ext.split(".")[-1]  
        clean_style_code = "_".join(filename_parts.split("_")[:2])  
        matched_style = next((style_db[key] for key in style_db if key.endswith(f".{clean_style_code}")), "Unknown")
        
        if matched_style == "Unknown":
            clean_style_code = filename_parts.split("_")[0]
            matched_style = next((style_db[key] for key in style_db if key.endswith(f".{clean_style_code}")), "Unknown")
            
        return matched_style
    except IndexError:
        return "Unknown"

def display_matching_results(cabinet_type, dominant_rgb, dominant_lab, matching_images, final_style, dataset_directory, style_db):
    """
    Display matching results in a single horizontal line
    """
    st.markdown("---")
    st.subheader(f"🎯 {cabinet_type} Results")

    # Results summary
    with st.container():
        st.markdown("**📊 Analysis Results**")
        st.write(f"**Style:** {final_style}")
        st.write(f"**RGB:** {np.array(dominant_rgb)}")
        color_swatch = np.full((80, 80, 3), dominant_rgb, dtype=np.uint8)
        st.image(color_swatch, caption="Dominant Color", width=80)
        st.write(f"**LAB Values:** L={dominant_lab[0]:.1f}, A={dominant_lab[1]:.1f}, B={dominant_lab[2]:.1f}")
        st.write(f"**Matches Found:** {len(matching_images)}")

    # Matching images section
    if matching_images:
        st.markdown("**🖼️ Best Matching Cabinet Images**")
        images = []
        captions = []
        for i, (img_name, deltaE, similarity, rgb) in enumerate(matching_images[:10]):
            img_path = os.path.join(dataset_directory, img_name)
            if os.path.exists(img_path):
                images.append(img_path)
                captions.append(f"Match {img_name}\nΔE: {deltaE:.1f}\nSim: {similarity:.1%}")
        if images:
            st.image(images, caption=captions, width=120)
    else:
        st.warning("**❌ No matching images found (≥ 85% similarity)**")

def is_likely_white_cabinet(patch):
    """
    Detect if a cabinet patch is likely white based on LAB values
    """
    # Convert patch to LAB
    patch_lab = rgb2lab(patch.astype(np.float32) / 255.0)
    
    # Calculate mean LAB values
    mean_l = np.mean(patch_lab[:, :, 0])
    mean_a = np.mean(patch_lab[:, :, 1])
    mean_b = np.mean(patch_lab[:, :, 2])
    
    # White detection criteria:
    # - High lightness (L > 70)
    # - Low chroma (small a and b values, close to 0)
    # - Check if it's in the "white zone"
    
    is_bright = mean_l > 70
    is_achromatic = abs(mean_a) < 15 and abs(mean_b) < 15
    
    return is_bright and is_achromatic

def correct_white_color(rgb_color, patch):
    """
    If the color is likely white but appears warm, correct it
    """
    if is_likely_white_cabinet(patch):
        # Convert to LAB
        lab_color = rgb2lab(np.array(rgb_color, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
        
        # If it's a white cabinet, neutralize the color cast
        if lab_color[0] > 70:  # High lightness
            # Reduce a and b values (color cast) while preserving lightness
            corrected_lab = np.array([lab_color[0], lab_color[1] * 0.3, lab_color[2] * 0.3])
            corrected_rgb = lab2rgb(corrected_lab.reshape(1, 1, 3))[0, 0]
            corrected_rgb = tuple(int(c * 255) for c in corrected_rgb)
            return corrected_rgb
    
    return rgb_color

def remove_color_outliers(colors, method='distance', contamination=0.2):
    """
    Remove outlier colors using statistical methods before analysis
    
    Parameters:
    - colors: List of RGB tuples
    - method: 'distance' (pairwise distance), 'iqr' (Interquartile Range), or 'isolation' (Isolation Forest)
    - contamination: Expected proportion of outliers (for isolation forest)
    
    Returns:
    - Cleaned list of colors without outliers
    - List of outlier indices
    """
    if len(colors) <= 2:
        return colors, []  # Not enough data for outlier detection
    
    # Convert to LAB for perceptually uniform analysis
    colors_lab = np.array([rgb2lab(np.array(color, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0] 
                          for color in colors])
    
    if method == 'distance':
        # Pairwise distance method - works better for small samples (3-5 colors)
        # Calculate pairwise Delta E distances between all colors
        n = len(colors_lab)
        distances = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i, j] = deltaE_ciede2000(colors_lab[i], colors_lab[j])
        
        # Calculate average distance of each color to all others
        avg_distances = np.mean(distances, axis=1)
        
        # Find the color with the highest average distance (most different from others)
        # This is the outlier
        outlier_idx = np.argmax(avg_distances)
        max_avg_distance = avg_distances[outlier_idx]
        
        # Determine if it's truly an outlier
        # If the most distant color is significantly farther than others, it's an outlier
        other_distances = np.delete(avg_distances, outlier_idx)
        
        # Outlier criteria: 
        # 1. Max distance is > 1.5x the median of other distances
        # 2. Max distance is > 15 Delta E units (perceptually noticeable)
        median_other = np.median(other_distances)
        
        is_outlier = (max_avg_distance > median_other * 1.3) and (max_avg_distance > 12)
        
        if is_outlier:
            outlier_indices = [outlier_idx]
        else:
            outlier_indices = []
    
    elif method == 'iqr':
        # IQR method - more conservative, works better with more data
        outlier_indices = []
        
        # Calculate IQR for each LAB channel
        for channel in range(3):
            Q1 = np.percentile(colors_lab[:, channel], 25)
            Q3 = np.percentile(colors_lab[:, channel], 75)
            IQR = Q3 - Q1
            
            # Define outlier bounds (using 1.5 * IQR)
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Find outliers in this channel
            channel_outliers = np.where((colors_lab[:, channel] < lower_bound) | 
                                       (colors_lab[:, channel] > upper_bound))[0]
            outlier_indices.extend(channel_outliers)
        
        # Get unique outlier indices
        outlier_indices = list(set(outlier_indices))
    
    elif method == 'isolation':
        # Isolation Forest - more aggressive
        from sklearn.ensemble import IsolationForest
        
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        predictions = iso_forest.fit_predict(colors_lab)
        
        # -1 indicates outliers
        outlier_indices = np.where(predictions == -1)[0].tolist()
    
    # Remove outliers
    cleaned_colors = [colors[i] for i in range(len(colors)) if i not in outlier_indices]
    
    # IMPORTANT: For the 'distance' method with 3 colors, we WANT to remove the outlier
    # even if it means going down to 2 colors (which is still valid for analysis)
    # Only enforce minimum of 2 if we would go below that
    if len(cleaned_colors) < 2:
        # Only if we'd have less than 2 colors, keep the least extreme outlier
        if len(colors) == 3 and len(outlier_indices) == 2:
            # If 2 out of 3 were marked as outliers, keep the one closest to median
            median_lab = np.median(colors_lab, axis=0)
            distances_to_median = [np.linalg.norm(colors_lab[i] - median_lab) for i in outlier_indices]
            keep_idx = outlier_indices[np.argmin(distances_to_median)]
            cleaned_colors = [colors[i] for i in range(len(colors)) if i not in outlier_indices or i == keep_idx]
            outlier_indices = [idx for idx in outlier_indices if idx != keep_idx]
        else:
            # Fallback: keep all colors
            cleaned_colors = colors
            outlier_indices = []
    
    return cleaned_colors, outlier_indices

def detect_color_anomalies_and_merge(wall_colors, base_tall_colors):
    """
    Use anomaly detection to determine if wall and base/tall colors should be merged
    FLEXIBLE MODE: Uses weighted scoring system with configurable thresholds
    """
    if not wall_colors or not base_tall_colors:
        return False, None, None, None, None, "Insufficient data"
    
    # STEP 1: Remove outliers from each cabinet type separately
    wall_method = 'distance' if len(wall_colors) <= 5 else 'iqr'
    base_tall_method = 'distance' if len(base_tall_colors) <= 5 else 'iqr'

    wall_colors_clean, wall_outlier_indices = remove_color_outliers(wall_colors, method=wall_method)
    base_tall_colors_clean, base_tall_outlier_indices = remove_color_outliers(base_tall_colors, method=base_tall_method)
    
    # Store outlier information for reporting
    outlier_info = {
        'wall_outliers_removed': len(wall_outlier_indices),
        'wall_outlier_indices': wall_outlier_indices,
        'wall_original_count': len(wall_colors),
        'wall_clean_count': len(wall_colors_clean),
        'base_tall_outliers_removed': len(base_tall_outlier_indices),
        'base_tall_outlier_indices': base_tall_outlier_indices,
        'base_tall_original_count': len(base_tall_colors),
        'base_tall_clean_count': len(base_tall_colors_clean)
    }
    
    # Get dominant colors for each type
    wall_dominant = get_median_rgb(wall_colors_clean)
    base_tall_dominant = get_median_rgb(base_tall_colors_clean)

    # Convert to LAB for perceptually uniform analysis
    wall_lab = rgb2lab(np.array(wall_dominant, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
    base_tall_lab = rgb2lab(np.array(base_tall_dominant, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
    
    # Calculate Delta E
    delta_e_value = deltaE_ciede2000(wall_lab, base_tall_lab)
    
    # Method 1: Statistical Analysis of Color Distributions
    all_colors = wall_colors_clean + base_tall_colors_clean
    all_colors_lab = np.array([rgb2lab(np.array(color, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0] 
                              for color in all_colors])
    
    # Method 2: DBSCAN Clustering to detect natural groupings
    scaler = StandardScaler()
    all_colors_scaled = scaler.fit_transform(all_colors_lab)
    
    # Use DBSCAN with adaptive eps based on data spread
    data_std = np.std(all_colors_scaled)
    eps = min(0.5, max(0.1, data_std * 0.8))  # Adaptive epsilon
    
    dbscan = DBSCAN(eps=eps, min_samples=2)
    clusters = dbscan.fit_predict(all_colors_scaled)
    
    # Method 3: Interquartile Range (IQR) Analysis
    wall_colors_lab = np.array([rgb2lab(np.array(color, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0] 
                               for color in wall_colors])
    base_tall_colors_lab = np.array([rgb2lab(np.array(color, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0] 
                                    for color in base_tall_colors])
    
    # Calculate statistical measures
    wall_mean = np.mean(wall_colors_lab, axis=0)
    base_tall_mean = np.mean(base_tall_colors_lab, axis=0)
    
    # Overall data statistics
    overall_mean = np.mean(all_colors_lab, axis=0)
    overall_std = np.std(all_colors_lab, axis=0)
    
    # Method 4: Z-score based anomaly detection
    wall_z_scores = np.abs(stats.zscore(wall_colors_lab - overall_mean))
    base_tall_z_scores = np.abs(stats.zscore(base_tall_colors_lab - overall_mean))
    
    # ========== WEIGHTED SCORING CRITERIA ==========
    # Each criterion contributes to overall score with different weights
    
    num_clusters = len(np.unique(clusters[clusters != -1]))
    
    # Define criteria with weights and scoring functions
    criteria_scores = {}
    
    # 1. Clustering Score (Weight: 30%)
    # Single cluster = 100%, 2 clusters = 50%, 3+ = 0%
    if num_clusters <= 1:
        cluster_score = 1.0
    elif num_clusters == 2:
        cluster_score = 0.5
    else:
        cluster_score = 0.0
    criteria_scores["cluster_analysis"] = {
        "score": cluster_score,
        "weight": 0.30,
        "weighted_score": cluster_score * 0.30,
        "description": f"{num_clusters} cluster(s)",
        "status": "✅" if cluster_score >= 0.5 else "⚠️" if cluster_score > 0 else "❌"
    }
    
    # 2. Delta E Score (Weight: 35%)
    # < 10 = 100%, 10-15 = 70%, 15-20 = 40%, 20-30 = 20%, >30 = 0%
    if delta_e_value < 10:
        delta_e_score = 1.0
    elif delta_e_value < 15:
        delta_e_score = 0.7
    elif delta_e_value < 20:
        delta_e_score = 0.4
    elif delta_e_value < 30:
        delta_e_score = 0.2
    else:
        delta_e_score = 0.0
    criteria_scores["delta_e"] = {
        "score": delta_e_score,
        "weight": 0.35,
        "weighted_score": delta_e_score * 0.35,
        "description": f"ΔE = {delta_e_value:.1f}",
        "status": "✅" if delta_e_score >= 0.7 else "⚠️" if delta_e_score >= 0.4 else "❌"
    }
    
    # 3. Statistical Overlap Score (Weight: 15%)
    statistical_overlap = np.all(np.abs(wall_mean - base_tall_mean) < 2 * overall_std)
    overlap_score = 1.0 if statistical_overlap else 0.0
    criteria_scores["statistical_overlap"] = {
        "score": overlap_score,
        "weight": 0.15,
        "weighted_score": overlap_score * 0.15,
        "description": "Within 2σ" if statistical_overlap else "Beyond 2σ",
        "status": "✅" if overlap_score >= 0.5 else "❌"
    }
    
    # 4. Variance Score (Weight: 10%)
    mean_std = np.mean(overall_std)
    if mean_std < 10:
        variance_score = 1.0
    elif mean_std < 15:
        variance_score = 0.7
    elif mean_std < 20:
        variance_score = 0.4
    else:
        variance_score = 0.0
    criteria_scores["low_variance"] = {
        "score": variance_score,
        "weight": 0.10,
        "weighted_score": variance_score * 0.10,
        "description": f"σ = {mean_std:.1f}",
        "status": "✅" if variance_score >= 0.7 else "⚠️" if variance_score >= 0.4 else "❌"
    }
    
    # 5. Z-Score Normality (Weight: 10%)
    mean_wall_z = np.mean(wall_z_scores)
    mean_base_tall_z = np.mean(base_tall_z_scores)
    z_normal = mean_wall_z < 3 and mean_base_tall_z < 3
    z_score = 1.0 if z_normal else 0.0
    criteria_scores["z_score_normal"] = {
        "score": z_score,
        "weight": 0.10,
        "weighted_score": z_score * 0.10,
        "description": "Normal" if z_normal else "Anomalous",
        "status": "✅" if z_score >= 0.5 else "❌"
    }
    
    # Calculate total weighted score (0-100%)
    total_weighted_score = sum(c["weighted_score"] for c in criteria_scores.values())
    total_score_percentage = total_weighted_score * 100
    
    # ========== DECISION THRESHOLDS ==========
    # High Confidence: >= 75% → Merge
    # Medium Confidence: 60-75% → Merge with caution
    # Low Confidence: < 60% → Don't merge
    
    MERGE_THRESHOLD_HIGH = 0.75  # 75%
    MERGE_THRESHOLD_MEDIUM = 0.60  # 60%
    
    should_merge = total_weighted_score >= MERGE_THRESHOLD_MEDIUM
    
    if total_weighted_score >= MERGE_THRESHOLD_HIGH:
        confidence_level = "high"
        confidence_text = "🟢 High Confidence"
    elif total_weighted_score >= MERGE_THRESHOLD_MEDIUM:
        confidence_level = "medium"
        confidence_text = "🟡 Medium Confidence"
    else:
        confidence_level = "low"
        confidence_text = "🔴 Low Confidence"
    
    # Analysis details for reporting
    analysis_details = {
        "delta_e": delta_e_value,
        "num_clusters": num_clusters,
        "overall_std": mean_std,
        "criteria_scores": criteria_scores,
        "total_weighted_score": total_weighted_score,
        "total_score_percentage": total_score_percentage,
        "confidence_level": confidence_level,
        "confidence_text": confidence_text,
        "should_merge": should_merge,
        "merge_threshold_high": MERGE_THRESHOLD_HIGH * 100,
        "merge_threshold_medium": MERGE_THRESHOLD_MEDIUM * 100,
        "outlier_info": outlier_info
    }
    
    if should_merge:
        # Colors are similar - merge them
        unified_dominant = get_median_rgb(all_colors)
        return True, unified_dominant, wall_dominant, base_tall_dominant, delta_e_value, analysis_details
    else:
        # Colors are different - keep separate
        return False, None, wall_dominant, base_tall_dominant, delta_e_value, analysis_details

    
def display_anomaly_analysis(analysis_details):
    """
    Display detailed scoring analysis with weighted percentages
    """
    st.markdown("**🔬 Color Similarity Analysis:**")
    
    # Overall Score - Big display
    total_score = analysis_details['total_score_percentage']
    confidence_text = analysis_details['confidence_text']
    should_merge = analysis_details['should_merge']
    
    # Display overall score prominently
    st.markdown("### 📊 Overall Similarity Score")
    
    # Progress bar for visual representation
    if total_score >= 75:
        st.success(f"**{confidence_text}: {total_score:.1f}%**")
    elif total_score >= 60:
        st.info(f"**{confidence_text}: {total_score:.1f}%**")
    else:
        st.error(f"**{confidence_text}: {total_score:.1f}%**")
    
    # Progress bar
    st.progress(total_score / 100)
    
    # Decision
    if should_merge:
        st.success(f"✅ **Decision: UNIFIED ANALYSIS** (Score ≥ {analysis_details['merge_threshold_medium']:.0f}%)")
    else:
        st.error(f"❌ **Decision: SEPARATE ANALYSIS** (Score < {analysis_details['merge_threshold_medium']:.0f}%)")
    
    st.markdown("---")
    
    # Detailed criteria breakdown
    st.markdown("### 📋 Criteria Breakdown")
    
    criteria_scores = analysis_details['criteria_scores']
    
    # Create a nice table format
    for criterion_key, criterion_data in criteria_scores.items():
        col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
        
        criterion_name = criterion_key.replace("_", " ").title()
        
        with col1:
            st.write(f"**{criterion_name}**")
            st.caption(criterion_data['description'])
        
        with col2:
            st.write(f"Weight: {criterion_data['weight']*100:.0f}%")
        
        with col3:
            score_pct = criterion_data['score'] * 100
            st.write(f"Score: {score_pct:.0f}%")
        
        with col4:
            st.write(criterion_data['status'])
        
        # Mini progress bar for each criterion
        st.progress(criterion_data['score'])
    
    # Threshold explanation
    st.markdown("---")
    st.markdown("### 🎯 Decision Thresholds")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🟢 High Confidence", f"≥ {analysis_details['merge_threshold_high']:.0f}%")
        st.caption("Strong merge")
    
    with col2:
        st.metric("🟡 Medium Confidence", f"{analysis_details['merge_threshold_medium']:.0f}-{analysis_details['merge_threshold_high']:.0f}%")
        st.caption("Cautious merge")
    
    with col3:
        st.metric("🔴 Low Confidence", f"< {analysis_details['merge_threshold_medium']:.0f}%")
        st.caption("Keep separate")
    
    # Show outlier removal info
    if 'outlier_info' in analysis_details:
        outlier_info = analysis_details['outlier_info']
        if outlier_info['wall_outliers_removed'] > 0 or outlier_info['base_tall_outliers_removed'] > 0:
            st.markdown("---")
            st.markdown("### 🧹 Outlier Removal")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Wall:** {outlier_info['wall_outliers_removed']} removed")
                st.caption(f"{outlier_info['wall_clean_count']}/{outlier_info['wall_original_count']} colors used")
            
            with col2:
                st.write(f"**Base/Tall:** {outlier_info['base_tall_outliers_removed']} removed")
                st.caption(f"{outlier_info['base_tall_clean_count']}/{outlier_info['base_tall_original_count']} colors used")

def display_unified_results_anomaly(unified_rgb, wall_rgb, base_tall_rgb, delta_e_value, analysis_details,
                                   wall_style, base_tall_style, color_db, style_db, dataset_directory):
    """
    Display results when colors are merged based on anomaly detection
    """
    st.markdown("---")
    st.subheader("🎯 Unified Cabinet Analysis")
    st.success(f"✨ **Similar colors detected via anomaly analysis - Unified analysis applied**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📊 Color Analysis**")
        st.write(f"**Unified RGB:** {np.array(unified_rgb)}")
        st.write(f"**Delta E Distance:** {delta_e_value:.1f}")
        
        # Display anomaly analysis results
        display_anomaly_analysis(analysis_details)
        
        # Show color comparison
        color_comparison = np.zeros((100, 300, 3), dtype=np.uint8)
        color_comparison[:, :100] = wall_rgb
        color_comparison[:, 100:200] = unified_rgb
        color_comparison[:, 200:] = base_tall_rgb
        
        st.image(color_comparison, caption=f"Wall → Unified → Base/Tall (ΔE: {delta_e_value:.1f})", width=300)
        
        # Calculate LAB and find matches
        unified_lab = rgb2lab(np.array(unified_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
        st.write(f"**LAB Values:** L={unified_lab[0]:.1f}, A={unified_lab[1]:.1f}, B={unified_lab[2]:.1f}")
    
    with col2:
        st.markdown("**🎨 Style Analysis**")
        
        # Determine final style
        if wall_style == base_tall_style:
            final_style = wall_style
            st.write(f"**Consistent Style:** {final_style}")
        else:
            final_style = base_tall_style
            st.write(f"**Mixed Styles Detected:**")
            st.write(f"- Wall: {wall_style}")
            st.write(f"- Base/Tall: {base_tall_style}")
            st.write(f"**Selected Style:** {final_style}")
        
        # Anomaly detection methodology
        st.markdown("**🧪 Detection Methods:**")
        st.write("• Clustering Analysis (DBSCAN)")
        st.write("• Statistical Distribution Analysis")
        st.write("• Z-score Outlier Detection")
        st.write("• Variance Analysis")
        st.write("• Delta E Distance Check")
    
    # Find matching images
    matching_images = find_matching_images(unified_lab, color_db, style_db)
    
    # Display matching results
    st.markdown("**🖼️ Matching Cabinet Images**")
    if matching_images:
        st.write(f"**Matches Found:** {len(matching_images)}")
        
        images = []
        captions = []
        for i, (img_name, deltaE, similarity, rgb) in enumerate(matching_images[:10]):
            img_path = os.path.join(dataset_directory, img_name)
            if os.path.exists(img_path):
                images.append(img_path)
                captions.append(f"Match {i+1}\n{img_name}\nΔE: {deltaE:.1f}\nSim: {similarity:.1%}")
        
        if images:
            st.image(images, caption=captions, width=120)
    else:
        st.warning("**❌ No matching images found (≥ 85% similarity)**")

# Update the main Streamlit interface - Remove the threshold slider and replace with anomaly detection
st.set_page_config(page_title="Cabinet Color Analysis", layout="wide")

st.title("🏠 Cabinet Style & Color Matching - Dual Analysis")
st.markdown("---")

# Dataset selection without threshold slider
col1, col2 = st.columns([3, 1])
with col1:
    dataset_options = {
        "NA Demo with SRGB": ("na_demo_wsrgb.json", "NADemo With sRGB Images"),
        "NA Demo without SRGB": ("na_demo_wosrgb.json", "NADemo Without sRGB Images"),
        "EMEA with SRGB": ("emea_wsrgb.json", "EMEA With sRGB Images"),
        "EMEA without SRGB": ("emea_wosrgb.json", "EMEA Without sRGB Images"),
        "NA Demo V2": ("na_demo_v2.json", "NA_Demo_V2"),
        "EMEA V2": ("emea_v2.json", "EMEA_V2"),
    }
    selected_dataset = st.selectbox("📁 Select Dataset", list(dataset_options.keys()))
    dataset_json, dataset_directory = dataset_options[selected_dataset]

with col2:
    st.info(f"**Dataset:** {dataset_json}")
    st.info("🤖 **Using Anomaly Detection**")

st.markdown("---")

uploaded_image = st.file_uploader("📤 Upload Kitchen Image", type=["jpg", "jpeg", "png"])

if uploaded_image:
    image = load_image(uploaded_image)
    
    # Display uploaded image
    st.subheader("📷 Uploaded Kitchen Image")
    st.image(image, caption="Original Kitchen Scene", use_container_width=True)
    
    with st.spinner("🔍 Analyzing cabinets..."):
        # Extract crops by type (5 crops per type)
        wall_crops, wall_labels, base_tall_crops, base_tall_labels = extract_crops_by_type(image, num_crops_per_type=5)

        # Create temporary directory for crops
        temp_crops = "temp_crops"
        os.makedirs(temp_crops, exist_ok=True)
        
        # Load SVM model
        svm_model = joblib.load("svc_2.pkl")
        style_mapping = {0: "Shaker", 1: "Slab", 2: "Ornate", 3: "Arch"}

        # Load datasets
        try:
            with open(dataset_json, "r") as f:
                color_db = json.load(f)
            with open("Map_499.json", "r") as f:
                style_db1 = json.load(f)
            with open("Map_589.json", "r") as f:
                style_db2 = json.load(f)
            style_db = {**style_db1.get("optionId:style", {}), **style_db2.get("optionId:style", {})}
        except FileNotFoundError as e:
            st.error(f"❌ Dataset file not found: {e}")
            st.stop()

    # Main analysis section
    st.markdown("## 🔬 Cabinet Analysis")
    
    analysis_col1, analysis_col2 = st.columns(2, gap="large")

    # Process Wall Cabinets
    with analysis_col1:
        if wall_crops:
            wall_median_colors, wall_predictions = process_cabinet_type(
                wall_crops, wall_labels, "Wall", temp_crops, svm_model, 
                max_crops_style=3, max_crops_color=5
            )
            
            if wall_predictions:
                wall_final_predicted_style = Counter(wall_predictions).most_common(1)[0][0]
                wall_final_style = style_mapping.get(wall_final_predicted_style, "Unknown")
            else:
                wall_final_style = "Unknown"
        else:
            st.subheader("🧱 Wall Cabinets")
            st.warning("❌ No wall cabinets detected")
            wall_median_colors = []
            wall_final_style = "Unknown"

    # Process Base + Tall Cabinets
    with analysis_col2:
        if base_tall_crops:
            base_tall_median_colors, base_tall_predictions = process_cabinet_type(
                base_tall_crops, base_tall_labels, "Base+Tall", temp_crops, svm_model, 
                max_crops_style=3, max_crops_color=5
            )
            
            if base_tall_predictions:
                base_tall_final_predicted_style = Counter(base_tall_predictions).most_common(1)[0][0]
                base_tall_final_style = style_mapping.get(base_tall_final_predicted_style, "Unknown")
            else:
                base_tall_final_style = "Unknown"
        else:
            st.subheader("🗄️ Base + Tall Cabinets")
            st.warning("❌ No base or tall cabinets detected")
            base_tall_median_colors = []
            base_tall_final_style = "Unknown"

    # Use anomaly detection instead of threshold
    if wall_median_colors and base_tall_median_colors:
    # Check if wall has only one crop - if so, skip unified analysis
        if len(wall_crops) == 1:
            st.markdown("---")
            st.warning("⚠️ **Only 1 wall cabinet detected - Skipping unified analysis**")
            st.info("📋 **Analysis will be performed separately for each cabinet type**")
            st.write("**Reason:** Single wall cabinet may not be representative for color comparison")
            
            # Process only base+tall cabinets in this case
            if base_tall_median_colors:
                base_tall_dominant_rgb = get_median_rgb(base_tall_median_colors)
                base_tall_dominant_lab = rgb2lab(np.array(base_tall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
                base_tall_matching_images = find_matching_images(base_tall_dominant_lab, color_db, style_db)
                display_matching_results("Base+Tall", base_tall_dominant_rgb, base_tall_dominant_lab,
                                    base_tall_matching_images, base_tall_final_style, dataset_directory, style_db)
            
            # Still show wall cabinet info but without unified analysis
            st.markdown("### 🧱 Single Wall Cabinet (Reference Only)")
            wall_dominant_rgb = get_median_rgb(wall_median_colors)
            wall_dominant_lab = rgb2lab(np.array(wall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
            
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Wall RGB:** {np.array(wall_dominant_rgb)}")
                wall_color_swatch = np.full((80, 80, 3), wall_dominant_rgb, dtype=np.uint8)
                st.image(wall_color_swatch, caption="Wall Cabinet Color", width=80)
            with col2:
                st.write(f"**Wall Style:** {wall_final_style}")
                st.caption("⚠️ Single crop - not used for matching")
        
        else:
            # Original anomaly detection logic for multiple wall crops
            should_merge, unified_color, wall_color, base_tall_color, delta_e_value, analysis_details = detect_color_anomalies_and_merge(
                wall_median_colors, base_tall_median_colors
            )
            
            if should_merge:
                # Display unified results with anomaly analysis
                display_unified_results_anomaly(
                    unified_color, wall_color, base_tall_color, delta_e_value, analysis_details,
                    wall_final_style, base_tall_final_style,
                    color_db, style_db, dataset_directory
                )
            else:
                # Display separate results with anomaly analysis info
                st.markdown("---")
                st.warning(f"🔍 **Colors are distinct (ΔE: {delta_e_value:.1f}) - Separate analysis applied**")
                
                # Show why they weren't merged
                display_anomaly_analysis(analysis_details)
                
                if wall_median_colors:
                    wall_dominant_rgb = get_median_rgb(wall_median_colors)
                    wall_dominant_lab = rgb2lab(np.array(wall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
                    wall_matching_images = find_matching_images(wall_dominant_lab, color_db, style_db)
                    display_matching_results("Wall", wall_dominant_rgb, wall_dominant_lab, 
                                        wall_matching_images, wall_final_style, dataset_directory, style_db)

                if base_tall_median_colors:
                    base_tall_dominant_rgb = get_median_rgb(base_tall_median_colors)
                    base_tall_dominant_lab = rgb2lab(np.array(base_tall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
                    base_tall_matching_images = find_matching_images(base_tall_dominant_lab, color_db, style_db)
                    display_matching_results("Base+Tall", base_tall_dominant_rgb, base_tall_dominant_lab,
                                        base_tall_matching_images, base_tall_final_style, dataset_directory, style_db)

    elif wall_median_colors and len(wall_crops) == 1:
        # Handle case where we have only wall cabinets and it's just one crop
        st.markdown("---")
        st.warning("⚠️ **Only 1 wall cabinet detected - Insufficient for analysis**")
        st.info("📋 **Need multiple cabinets or base/tall cabinets for proper color matching**")
        
        # Show basic info but no matching
        st.markdown("### 🧱 Single Wall Cabinet (Reference Only)")
        wall_dominant_rgb = get_median_rgb(wall_median_colors)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Wall RGB:** {np.array(wall_dominant_rgb)}")
            wall_color_swatch = np.full((80, 80, 3), wall_dominant_rgb, dtype=np.uint8)
            st.image(wall_color_swatch, caption="Wall Cabinet Color", width=80)
        with col2:
            st.write(f"**Wall Style:** {wall_final_style}")
            st.caption("⚠️ Single crop - insufficient for matching")

    else:
        # Handle cases where only one type of cabinet is detected (but with multiple crops)
        if wall_median_colors and len(wall_crops) > 1:
            wall_dominant_rgb = get_median_rgb(wall_median_colors)
            wall_dominant_lab = rgb2lab(np.array(wall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
            wall_matching_images = find_matching_images(wall_dominant_lab, color_db, style_db)
            display_matching_results("Wall", wall_dominant_rgb, wall_dominant_lab, 
                                wall_matching_images, wall_final_style, dataset_directory, style_db)
        
        if base_tall_median_colors:
            base_tall_dominant_rgb = get_median_rgb(base_tall_median_colors)
            base_tall_dominant_lab = rgb2lab(np.array(base_tall_dominant_rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0)[0, 0]
            base_tall_matching_images = find_matching_images(base_tall_dominant_lab, color_db, style_db)
            display_matching_results("Base+Tall", base_tall_dominant_rgb, base_tall_dominant_lab,
                                base_tall_matching_images, base_tall_final_style, dataset_directory, style_db)

    # Enhanced Summary section - Updated to handle single wall crop case
    st.markdown("---")
    st.markdown("## 📋 Analysis Summary")

    summary_container = st.container()
    with summary_container:
        sum_col1, sum_col2, sum_col3 = st.columns(3)
        
        with sum_col1:
            st.markdown("### 🧱 Wall Cabinets")
            if wall_crops:
                if len(wall_crops) == 1:
                    st.warning(f"⚠️ Detected: {len(wall_crops)} cabinet (insufficient)")
                    st.caption("Need ≥2 crops for analysis")
                else:
                    crops_for_style = min(len(wall_crops), 3)
                    crops_for_color = min(len(wall_crops), 5)
                    st.success(f"✅ Detected: {len(wall_crops)} cabinets")
                    st.info(f"🎨 Style crops: {crops_for_style}")
                    st.info(f"🎨 Color crops: {crops_for_color}")
                
                if 'wall_final_style' in locals():
                    st.info(f"🎨 Style: {wall_final_style}")
                if 'wall_matching_images' in locals():
                    st.info(f"🔍 Matches: {len(wall_matching_images)}")
            else:
                st.error("❌ No wall cabinets detected")

        with sum_col2:
            st.markdown("### 🗄️ Base + Tall Cabinets")
            if base_tall_crops:
                crops_for_style = min(len(base_tall_crops), 3)
                crops_for_color = min(len(base_tall_crops), 5)
                st.success(f"✅ Detected: {len(base_tall_crops)} cabinets")
                st.info(f"🎨 Style crops: {crops_for_style}")
                st.info(f"🎨 Color crops: {crops_for_color}")
                if 'base_tall_final_style' in locals():
                    st.info(f"🎨 Style: {base_tall_final_style}")
                if 'base_tall_matching_images' in locals():
                    st.info(f"🔍 Matches: {len(base_tall_matching_images)}")
            else:
                st.error("❌ No base/tall cabinets detected")

        with sum_col3:
            st.markdown("### 📊 Overall Analysis")
            total_cabinets = len(wall_crops) + len(base_tall_crops)
            
            # Adjust calculations for single wall crop case
            if len(wall_crops) == 1:
                total_style_crops = min(len(base_tall_crops), 3)  # Only count base/tall
                total_color_crops = min(len(base_tall_crops), 5)   # Only count base/tall
                analysis_status = "⚠️ Limited (Single Wall)"
            else:
                total_style_crops = min(len(wall_crops), 3) + min(len(base_tall_crops), 3)
                total_color_crops = min(len(wall_crops), 5) + min(len(base_tall_crops), 5)
                analysis_status = "✅ Complete"
            
            st.metric("Total Cabinets", total_cabinets)
            st.metric("Style Crops", total_style_crops)
            st.metric("Color Crops", total_color_crops)
            st.write(f"**Status:** {analysis_status}")
            
            # Show anomaly detection results if both cabinet types exist and wall has multiple crops
            if 'analysis_details' in locals() and len(wall_crops) > 1:
                # Use 'total_score_percentage' instead of 'confidence'
                st.metric("Similarity Score", f"{analysis_details['total_score_percentage']:.1f}%")
                
                # Show confidence level with color coding
                confidence_level = analysis_details['confidence_level']
                if confidence_level == 'high':
                    st.success(f"**Confidence:** 🟢 High")
                elif confidence_level == 'medium':
                    st.info(f"**Confidence:** 🟡 Medium")
                else:
                    st.error(f"**Confidence:** 🔴 Low")
                
                if 'should_merge' in locals():
                    merge_status = "🤖 Unified" if should_merge else "🤖 Separate"
                    st.write(f"**Decision:** {merge_status}")
            elif len(wall_crops) == 1:
                st.write(f"**Decision:** ⚠️ Single Wall Skip")
