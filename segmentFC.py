from pathlib import Path
import cv2
import numpy as np

def segment_image(
    input_path: str | Path,
    picture_path: str | Path,
    blur_kernel: tuple[int, int] = (5, 5),
    invert: bool = True,
    save_file: bool = True,
    return_mask: bool = False,
    draw_contours: bool = False,
    middle_band_fraction: float = 0.3,
) -> Path | tuple[Path, np.ndarray]:
    """Segment the centered horizontal band of an image using Otsu thresholding."""
    clean_input = Path(str(input_path).strip("\"' ")).expanduser()
    clean_picture = Path(str(picture_path).strip("\"' ")).expanduser()
    output_dir = clean_picture / "segment"

    if any(size <= 0 or size % 2 == 0 for size in blur_kernel):
        raise ValueError("blur_kernel values must be positive odd numbers")
    if not 0 < middle_band_fraction <= 1:
        raise ValueError("middle_band_fraction must be greater than 0 and at most 1")

    # Carregar diretamente em escala de cinza economiza decodificação de 3 canais e conversão de cor
    grayscale = cv2.imread(str(clean_input), cv2.IMREAD_GRAYSCALE)
    if grayscale is None:
        raise FileNotFoundError(f"Could not load input image: {clean_input}")

    image_height = grayscale.shape[0]
    band_height = max(1, round(image_height * middle_band_fraction))
    band_top = (image_height - band_height) // 2
    grayscale = grayscale[band_top : band_top + band_height, :]

    smoothed = cv2.GaussianBlur(grayscale, blur_kernel, 0)
    thresh_type = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
    _, mask = cv2.threshold(smoothed, 0, 255, thresh_type)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{clean_input.stem}_segmentada.png"
    if save_file:
        if not cv2.imwrite(str(output_file), mask):
            raise OSError(f"Could not save segmentation mask: {output_file}")

    if draw_contours:
        image = cv2.imread(str(clean_input), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not load input image: {clean_input}")
        image = image[band_top : band_top + band_height, :]

        contours, _ = cv2.findContours(
            mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
        contour_file = output_dir / f"{clean_input.stem}_segmentada_contornada.png"
        if not cv2.imwrite(str(contour_file), image):
            raise OSError(f"Could not save contour image: {contour_file}")

    if return_mask:
        return output_file, mask
    return output_file
