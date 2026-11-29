import csv
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path


import cv2
import numpy as np

# Watershed separates touching/overlapping objects; kept constant so callers
# don't need to pick a mode every time.
# ==============================================================================
# CONFIGURAÇÕES GERAIS (ALTERE AQUI CONFORME NECESSÁRIO)
# ==============================================================================
# Watershed separa objetos tocando/sobrepostos ("watershed" ou "components")
TOUCHING_OBJECTS_MODE = "watershed"

# Opções de salvamento padrão na função run():
SALVAR_IMAGEM_CONTADA = False   # Altere para False se NÃO quiser salvar a imagem contada (.png)
SAVE_COUNTED_IMAGE = SALVAR_IMAGEM_CONTADA

SALVAR_RELATORIO_CSV = False   # Altere para True caso queira salvar o relatório em CSV (.csv)
SAVE_REPORT = SALVAR_RELATORIO_CSV
# ==============================================================================


@dataclass
class ObjectMeasurement:
    label: int
    area: int
    x: int
    y: int
    width: int
    height: int
    centroid_x: float
    centroid_y: float


def load_mask(input_path: str | Path | np.ndarray) -> np.ndarray:
    """Load a lossless mask and normalize it to exact binary values."""
    if isinstance(input_path, np.ndarray):
        mask = input_path
    else:
        clean_path = Path(str(input_path).strip("\"' ")).expanduser()
        mask = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not load segmentation mask: {clean_path}")
    if mask.ndim != 2:
        raise ValueError("mask must be a single-channel grayscale image")
    return mask


def _validate_mask(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("mask must be a single-channel grayscale image")
    return mask


def _morphology_kernel(kernel_size: int) -> np.ndarray:
    if kernel_size < 0:
        raise ValueError("kernel_size cannot be negative")
    if kernel_size == 0:
        return np.ones((1, 1), np.uint8)
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * kernel_size + 1, 2 * kernel_size + 1)
    )


def _preprocess_mask(
    mask: np.ndarray,
    opening_radius: int,
    closing_radius: int,
    dilation_radius: int,
    dilation_iterations: int,
) -> np.ndarray:
    if dilation_iterations < 0:
        raise ValueError("dilation_iterations cannot be negative")

    processed = _validate_mask(mask)
    if opening_radius:
        kernel = _morphology_kernel(opening_radius)
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
    if closing_radius:
        kernel = _morphology_kernel(closing_radius)
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
    if dilation_radius and dilation_iterations:
        kernel = _morphology_kernel(dilation_radius)
        processed = cv2.dilate(processed, kernel, iterations=dilation_iterations)
    return processed


def _measure_components(
    labels: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    minimum_area: int,
) -> list[ObjectMeasurement]:
    measurements = []
    for label in range(1, stats.shape[0]):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue
        measurements.append(
            ObjectMeasurement(
                label=label,
                area=area,
                x=int(stats[label, cv2.CC_STAT_LEFT]),
                y=int(stats[label, cv2.CC_STAT_TOP]),
                width=int(stats[label, cv2.CC_STAT_WIDTH]),
                height=int(stats[label, cv2.CC_STAT_HEIGHT]),
                centroid_x=float(centroids[label, 0]),
                centroid_y=float(centroids[label, 1]),
            )
        )
    return measurements


def _component_labels(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return cv2.connectedComponentsWithStats(mask, connectivity=8)


def _watershed_labels(
    mask: np.ndarray,
    distance_ratio: float,
    watershed_kernel_size: int,
) -> np.ndarray:
    if not 0 < distance_ratio <= 1:
        raise ValueError("distance_ratio must be greater than 0 and at most 1")
    if watershed_kernel_size <= 0 or watershed_kernel_size % 2 == 0:
        raise ValueError("watershed_kernel_size must be a positive odd number")

    kernel = np.ones((watershed_kernel_size, watershed_kernel_size), np.uint8)
    component_count, component_labels, _, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    result = np.zeros(mask.shape, dtype=np.int32)
    next_label = 2

    for component_id in range(1, component_count):
        component = np.uint8(component_labels == component_id) * 255
        distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        d_max = distance.max()
        if d_max == 0:
            continue

        _, sure_foreground = cv2.threshold(
            distance, float(distance_ratio * d_max), 255, cv2.THRESH_BINARY
        )
        sure_foreground = cv2.morphologyEx(
            sure_foreground.astype(np.uint8), cv2.MORPH_OPEN, kernel
        )
        marker_count, markers = cv2.connectedComponents(sure_foreground)

        if marker_count <= 2:
            result[component > 0] = next_label
            next_label += 1
            continue

        background = cv2.dilate(component, kernel, iterations=1)
        unknown = cv2.subtract(background, sure_foreground)
        markers += 1
        markers[unknown > 0] = 0
        component_markers = cv2.watershed(
            cv2.cvtColor(component, cv2.COLOR_GRAY2BGR), markers
        )

        for marker_id in np.unique(component_markers):
            if marker_id <= 1:
                continue
            result[component_markers == marker_id] = next_label
            next_label += 1

    return result


def _exclude_border_components(mask: np.ndarray) -> np.ndarray:
    component_count, labels, _, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    border_labels = np.unique(
        np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    )
    keep = np.ones(component_count, dtype=bool)
    keep[0] = False
    keep[border_labels] = False
    return np.uint8(keep[labels]) * 255


def _measure_label_image(
    labels: np.ndarray,
    minimum_area: int,
) -> list[ObjectMeasurement]:
    """Mede componentes conectados do watershed de forma vetorizada ultra-rápida."""
    if labels.size == 0:
        return []
    H, W = labels.shape
    flat = labels.ravel()
    valid_mask = flat > 1
    if not np.any(valid_mask):
        return []

    valid_indices = np.flatnonzero(valid_mask)
    valid_lbls = flat[valid_indices]

    sort_order = np.argsort(valid_lbls, kind="stable")
    sorted_lbls = valid_lbls[sort_order]
    sorted_indices = valid_indices[sort_order]

    unique_lbls, split_indices = np.unique(sorted_lbls, return_index=True)
    split_indices = np.append(split_indices, len(sorted_indices))

    measurements = []
    for i, lbl in enumerate(unique_lbls):
        area = int(split_indices[i + 1] - split_indices[i])
        if area < minimum_area:
            continue
        pix_idx = sorted_indices[split_indices[i] : split_indices[i + 1]]
        ys = pix_idx // W
        xs = pix_idx % W
        ymin, ymax = int(ys.min()), int(ys.max())
        xmin, xmax = int(xs.min()), int(xs.max())
        measurements.append(
            ObjectMeasurement(
                label=int(lbl),
                area=area,
                x=xmin,
                y=ymin,
                width=xmax - xmin + 1,
                height=ymax - ymin + 1,
                centroid_x=float(xs.mean()),
                centroid_y=float(ys.mean()),
            )
        )
    return measurements


def _annotate(
    mask: np.ndarray,
    labels: np.ndarray,
    measurements: list[ObjectMeasurement],
) -> np.ndarray:
    """Desenha contornos usando recortes locais (sub-crops), evitando varrer a imagem inteira repetidamente."""
    result = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    pad = 2
    H, W = mask.shape
    for order, measurement in enumerate(measurements, start=1):
        x1 = max(0, measurement.x - pad)
        y1 = max(0, measurement.y - pad)
        x2 = min(W, measurement.x + measurement.width + pad)
        y2 = min(H, measurement.y + measurement.height + pad)

        sub_mask = np.uint8(labels[y1:y2, x1:x2] == measurement.label) * 255
        contours, _ = cv2.findContours(
            sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for c in contours:
            c += [x1, y1]
            cv2.drawContours(result, [c], -1, (0, 255, 0), 2)
        cv2.putText(
            result,
            str(order),
            (measurement.x, max(20, measurement.y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        result,
        f"Total de itens: {len(measurements)}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3,
    )
    return result


def count_objects_detailed(
    mask: np.ndarray,
    mode: str = TOUCHING_OBJECTS_MODE,
    minimum_area: int = 100,
    opening_radius: int = 0,
    closing_radius: int = 0,
    dilation_radius: int = 0,
    dilation_iterations: int = 0,
    distance_ratio: float = 0.65,
    watershed_kernel_size: int = 3,
    annotate: bool = True,
    exclude_border_objects: bool = False,
) -> tuple[list[ObjectMeasurement], np.ndarray | None]:
    """Count objects and return measurements plus an annotated image."""
    if mode not in {"components", "watershed"}:
        raise ValueError("mode must be 'components' or 'watershed'")
    if minimum_area < 0:
        raise ValueError("minimum_area cannot be negative")

    processed = _preprocess_mask(
        mask,
        opening_radius,
        closing_radius,
        dilation_radius,
        dilation_iterations,
    )
    if exclude_border_objects:
        processed = _exclude_border_components(processed)

    if mode == "components":
        labels, stats, centroids = _component_labels(processed)
        measurements = _measure_components(
            labels, stats, centroids, minimum_area
        )
    else:
        labels = _watershed_labels(
            processed, distance_ratio, watershed_kernel_size
        )
        measurements = _measure_label_image(labels, minimum_area)
    annotated = _annotate(processed, labels, measurements) if annotate else None
    return measurements, annotated


def count_objects(
    mask: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    dilation_iterations: int = 1,
    minimum_area: float = 100.0,
) -> tuple[int, np.ndarray]:
    """Compatibility wrapper using the previous dilation-based behavior."""
    if kernel_size[0] != kernel_size[1] or kernel_size[0] % 2 == 0:
        raise ValueError("kernel_size must be a square with an odd size")
    radius = (kernel_size[0] - 1) // 2
    measurements, result = count_objects_detailed(
        mask,
        mode="components",
        minimum_area=int(minimum_area),
        dilation_radius=radius,
        dilation_iterations=dilation_iterations,
    )
    return len(measurements), result


def count_objects_from_file(
    input_path: str | Path | np.ndarray,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    report_format: str | None = None,
    **options: object,
) -> tuple[int, np.ndarray | None]:
    """Count objects from a mask file or array and optionally save image/report output."""
    annotate = options.pop("annotate", output_path is not None)
    measurements, result = count_objects_detailed(
        load_mask(input_path),
        annotate=bool(annotate),
        **options,
    )
    if output_path is not None and result is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), result):
            raise OSError(f"Could not save contour result: {output}")
    if report_path is not None:
        export_measurements(measurements, report_path, report_format)
    return len(measurements), result


def export_measurements(
    measurements: list[ObjectMeasurement],
    output_path: str | Path,
    report_format: str | None = None,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_format = report_format or output.suffix.lower().lstrip(".")
    rows = [asdict(measurement) for measurement in measurements]
    if report_format == "json":
        output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    elif report_format == "csv":
        with output.open("w", newline="", encoding="utf-8") as file:
            fieldnames = [field.name for field in fields(ObjectMeasurement)]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError("report format must be csv or json")


def run(
    input_path: str | Path | np.ndarray | tuple[Path | str, np.ndarray] | None = None,
    picture_path: str | Path | None = None,
    salvar_imagem: bool | None = None,
    salvar_csv: bool | None = None,
    save_image: bool | None = None,
    save_report: bool | None = None,
    **options: object,
) -> int:
    """Run the full counting pipeline with one call/command.

    Executa a contagem a partir de uma máscara e retorna o total de itens.
    Suporta caminho em disco, array numpy ou tupla (caminho, array) para evitar I/O de disco.
    """
    if salvar_imagem is None:
        salvar_imagem = save_image if save_image is not None else SALVAR_IMAGEM_CONTADA

    if salvar_csv is None:
        salvar_csv = save_report if save_report is not None else SALVAR_RELATORIO_CSV

    if input_path is None:
        input_path = input("Input mask path: ")
    picture_input = picture_path or input("Picture path: ")
    clean_picture = Path(str(picture_input).strip("\"' ")).expanduser()

    if isinstance(input_path, tuple) and len(input_path) == 2:
        raw_path, mask_source = input_path
        clean_input = Path(str(raw_path).strip("\"' ")).expanduser()
    elif isinstance(input_path, np.ndarray):
        clean_input = Path("mascara_memoria")
        mask_source = input_path
    else:
        clean_input = Path(str(input_path).strip("\"' ")).expanduser()
        mask_source = clean_input

    counter_dir = clean_picture / "counter"
    output_path = (counter_dir / f"{clean_input.stem}_contada.png") if salvar_imagem else None
    report_path = (counter_dir / f"{clean_input.stem}_relatorio.csv") if salvar_csv else None

    total, _ = count_objects_from_file(
        mask_source,
        output_path,
        report_path,
        **options,
    )
    print(f"Número total de itens detectados: {total}")
    if output_path is not None:
        print(f"Result saved to: {output_path}")
    return total
