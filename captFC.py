import platform
from pathlib import Path
import cv2

def iniciar_camera(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    warmup_frames: int = 5,
) -> cv2.VideoCapture | None:
    """Inicializa e configura a webcam USB com backend e resolução otimizados."""
    backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
    webcam = cv2.VideoCapture(camera_index, backend)

    if not webcam.isOpened():
        print(f"Erro: Não foi possível acessar a webcam no índice {camera_index}.")
        return None

    # Codec MJPG (ótimo desempenho no barramento USB do Raspberry Pi)
    webcam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Reduz buffer para 1 frame para evitar defasagem temporal
    webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    real_w = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))
    real_h = int(webcam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Câmera] Inicializada com sucesso (Índice {camera_index}, Resolução: {real_w}x{real_h})")

    # Descarta frames iniciais para calibração de exposição e balanço de branco
    for _ in range(max(1, warmup_frames)):
        webcam.grab()

    return webcam


def capturar_foto_por_comando(
    diretorio_destino: str | Path,
    webcam: cv2.VideoCapture,
    discard_stale_frames: int = 2,
    quality: int = 95,
) -> Path | None:
    """Captura um quadro da webcam aberta, descartando buffers antigos, e salva no diretório de destino."""
    if not webcam.isOpened():
        print("Erro: Não foi possível acessar a webcam.")
        return None

    # Descarta frames antigos acumulados no buffer do driver durante espera
    for _ in range(discard_stale_frames):
        webcam.grab()

    sucesso, frame = webcam.read()
    if not sucesso or frame is None:
        print("Erro: Falha ao ler quadro da câmera.")
        return None

    destino = Path(str(diretorio_destino).strip("\"' ")).expanduser()
    destino.mkdir(parents=True, exist_ok=True)
    caminho = destino / "img.jpg"

    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    if cv2.imwrite(str(caminho), frame, params):
        print(f"[Sucesso] Foto salva em: {caminho}")
        return caminho
    else:
        print(f"Erro ao salvar a foto em: {caminho}")
        return None


def capture_from_camera(
    camera_index: int = 0,
    warmup_frames: int = 5,
) -> Path | None:
    output_path = Path.cwd() / "foto" / "cam" / "captured_image.jpg"
    """Abre a câmera, descarta frames iniciais de aquecimento e salva uma imagem."""
    target_path = Path(str(output_path).strip("\"' ")).expanduser()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    import platform
    backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
    webcam = cv2.VideoCapture(camera_index, backend)
    if not webcam.isOpened():
        print(f"Erro: Não foi possível abrir a câmera no índice {camera_index}.")
        return None

    try:
        # Descartar frames iniciais para ajuste de auto-exposição/foco usando grab() (sem decodificar buffers na CPU)
        for _ in range(max(1, warmup_frames)):
            webcam.grab()

        sucesso, frame = webcam.read()
        if not sucesso or frame is None:
            print("Erro: Falha ao capturar imagem da câmera.")
            return None

        if cv2.imwrite(str(target_path), frame):
            print(f"[Sucesso] Imagem capturada e salva em: {target_path}")
            return target_path
        else:
            print(f"Erro ao salvar imagem em: {target_path}")
            return None
    finally:
        webcam.release()

if __name__ == "__main__":
    capture_from_camera()
