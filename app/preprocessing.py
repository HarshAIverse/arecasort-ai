import cv2
import numpy as np

def remove_background_in_memory(input_image):
    """
    Removes the background from an image using `rembg`, with a robust fallback.
    """
    # Downscale very large images to keep processing quick and responsive
    h, w = input_image.shape[:2]
    max_dim = 1024
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        input_image = cv2.resize(input_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    try:
        from rembg import remove
        _, buffer = cv2.imencode(".png", input_image)
        output_data = remove(buffer.tobytes())
        bg_removed_image = cv2.imdecode(np.frombuffer(output_data, np.uint8), cv2.IMREAD_UNCHANGED)
        if bg_removed_image is not None:
            return bg_removed_image
    except Exception as e:
        pass

    # Fallback background masking using Otsu thresholding + contour mask
    gray = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY) if len(input_image.shape) == 3 else input_image
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # If the corners are mostly bright, invert mask
    corners = [thresh[0, 0], thresh[0, -1], thresh[-1, 0], thresh[-1, -1]]
    if sum(corners) > 2 * 255:
        thresh = cv2.bitwise_not(thresh)

    b, g, r = cv2.split(input_image) if len(input_image.shape) == 3 else (input_image, input_image, input_image)
    rgba = cv2.merge([b, g, r, thresh])
    return rgba


def process_arecanut_image_steps(input_image_path):
    """
    Processes the arecanut image step by step and returns intermediate results.
    """
    steps = {}

    # Read input image
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError("Unable to read the input image.")

    steps["Original Image"] = img

    # Step 1: Remove Background
    bg_removed_img = remove_background_in_memory(img)
    steps["Background Removed"] = bg_removed_img

    # Step 2: Resize to 128x128
    resized_img = cv2.resize(bg_removed_img, (128, 128), interpolation=cv2.INTER_AREA)
    steps["Resized Image (128x128)"] = resized_img

    # Step 3: Convert to Grayscale
    if resized_img.shape[-1] == 4:
        # If RGBA, blend on neutral black before grayscale conversion
        alpha = resized_img[:, :, 3] / 255.0
        rgb = resized_img[:, :, :3]
        composite = (rgb * alpha[:, :, np.newaxis]).astype(np.uint8)
        gray_img = cv2.cvtColor(composite, cv2.COLOR_BGR2GRAY)
    else:
        gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
    steps["Grayscale Image"] = gray_img

    # Step 4: Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray_img)
    steps["CLAHE Enhanced Image"] = clahe_img

    # Step 5: Apply Sharpening
    sharpening_kernel = np.array([[-1, -1, -1],
                                  [-1, 9, -1],
                                  [-1, -1, -1]])
    sharpened_image = cv2.filter2D(clahe_img, -1, sharpening_kernel)
    steps["Sharpened Image"] = sharpened_image

    # Step 6: Compute Sobel Gradient Magnitude
    sobelx = cv2.Sobel(sharpened_image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(sharpened_image, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.hypot(sobelx, sobely)
    max_val = np.max(gradient_magnitude)
    if max_val > 0:
        gradient_magnitude = np.uint8(255 * gradient_magnitude / max_val)
    else:
        gradient_magnitude = np.zeros_like(gradient_magnitude, dtype=np.uint8)
    steps["Sobel Gradient Magnitude"] = gradient_magnitude

    return steps


def preprocess_and_convert_to_array(image_path):
    """
    Preprocesses the uploaded image and converts it to a 128x128 array.
    """
    # Process the image
    steps = process_arecanut_image_steps(image_path)
    
    # Get the final processed image
    final_image = steps["Sobel Gradient Magnitude"]
    
    # Resize the final image to 128x128
    resized_image = cv2.resize(final_image, (128, 128), interpolation=cv2.INTER_AREA)
    
    # Convert to flattened array
    image_array = np.array(resized_image).flatten()
    
    return image_array