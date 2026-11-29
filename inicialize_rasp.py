import json
import sys
import time
from pathlib import Path


import captFC
import contFC
import mqttFC
import psutil
import segmentFC

from gpiozero import AngularServo
from gpiozero.pins.pigpio import PiGPIOFactory


# 1. Configuração da fábrica de pinos para usar hardware PWM via pigpio
pin_factory = PiGPIOFactory()

# 2. Definição do pino de controle
PINO_SERVO = 18  # GPIO 18 (Pino físico 12)

# Parâmetros padrão de pulso para servos padrão (SG90/MG995):
# 0.5 ms (-90°) até 2.5 ms (+90°), com centro em 1.5 ms (0°)
servo = AngularServo(
    PINO_SERVO,
    min_angle=-90,
    max_angle=90,
    min_pulse_width=0.0005,
    max_pulse_width=0.0025,
    pin_factory=pin_factory
)

def mover_servo(graus: float, direcao: str):
    """
    Move o servomotor para um ângulo específico a partir do centro.
    
    :param graus: Deslocamento angular (0 a 90 graus).
    :param direcao: 'esquerda' (ou 'e'), 'direita' (ou 'd'), ou 'centro' (ou 'c').
    """
    direcao_padronizada = direcao.strip().lower()

    # Validação e mapeamento do ângulo absoluto (-90° a +90°)
    if direcao_padronizada in ['centro', 'c']:
        angulo_final = 0.0
    elif direcao_padronizada in ['esquerda', 'esq', 'e', 'left', 'l']:
        if not (0 <= graus <= 90):
            raise ValueError("O valor de graus deve estar entre 0 e 90.")
        angulo_final = -float(graus)
    elif direcao_padronizada in ['direita', 'dir', 'd', 'right', 'r']:
        if not (0 <= graus <= 90):
            raise ValueError("O valor de graus deve estar entre 0 e 90.")
        angulo_final = float(graus)
    else:
        raise ValueError(f"Direção inválida: '{direcao}'. Use 'esquerda', 'direita' ou 'centro'.")

    # Envio do sinal ao servomotor
    servo.angle = angulo_final
    print(f"Mapeamento concluído: Movendo para {angulo_final}° (Sentido: {direcao_padronizada}, Offset: {graus}°)")
    
    # Tempo necessário para o mecanismo atingir o destino físico
    time.sleep(0.5)

def main():
    base_dir = Path(__file__).resolve().parent
    config_path = base_dir / "config.json"

    if not config_path.is_file():
        print(f"Erro: Arquivo de configuração não encontrado em: {config_path}")
        sys.exit(1)

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    except json.JSONDecodeError as err:
        print(f"Erro: Falha na sintaxe do arquivo config.json: {err}")
        sys.exit(1)
    except Exception as err:
        print(f"Erro ao ler config.json: {err}")
        sys.exit(1)

    BROKER_IP = config.get("broker_ip", "127.0.0.1")
    TOPIC = config.get("topic", "counter/cont")
    gate = int(config.get("port", 1883))
    MQTT_USERNAME = config.get("mqtt_username", "")
    MQTT_PASSWORD = config.get("mqtt_password", "")

    client = mqttFC.mqtt_config(BROKER_IP, gate, MQTT_USERNAME, MQTT_PASSWORD)

    # Calibragem inicial da medição de CPU antes do início do loop
    psutil.cpu_percent(interval=None)

    input("Pressione Enter para iniciar a publicação...")

    webcam = captFC.iniciar_camera(int(config.get("camera_index", 0)))
    if webcam is None:
        sys.exit(1)

    ncontagem = 0

    try:
        while True:  # Limita a 10 iterações, por exemplo
            inicio = time.time()
            
            picture_path = base_dir / "foto"

            try:
                input_path = captFC.capturar_foto_por_comando(
                    base_dir / "foto" / "cam", webcam
                )
                if input_path is None:
                    raise RuntimeError("Não foi possível capturar uma imagem da câmera.")

                try:
                    res = segmentFC.segment_image(
                        input_path,
                        picture_path,
                        return_mask=True,
                        draw_contours=config.get("draw_contours", False),
                    )
                    if isinstance(res, tuple):
                        segmented_archive, mask = res
                        run_arg = (segmented_archive, mask)
                    else:
                        segmented_archive = res
                        run_arg = segmented_archive
                except TypeError:
                    # Fallback se o segmentFC.py ainda for a versão antiga sem o parâmetro return_mask
                    segmented_archive = segmentFC.segment_image(input_path, picture_path)
                    run_arg = segmented_archive

                print(f"Segmented image saved to: {segmented_archive}")
                contagem = contFC.run(
                    run_arg,
                    picture_path,
                    exclude_border_objects=config.get("exclude_border_objects", False),
                )

                ncontagem += contagem
                side = ""
                if ncontagem < 50:
                    print("Total menor que 50")
                    print(f"Total até agora: {ncontagem}")
                else:
                    if side != "e":
                        side = "e"
                    else:
                        side = "d"
                    print(f"Total agora: {ncontagem}")
                    mover_servo(30, side)
                    ncontagem = 0
                info = client.publish(TOPIC, f"{contagem:.2f}")
                info.wait_for_publish()
            except Exception as err:
                print(f"Erro durante o processamento: {err}")
                sys.exit(1)

            fim = time.time()
            print(f"Tempo de execução da iteração: {fim - inicio:.2f} segundos")
            time.sleep(1)  # Pausa de 1 segundo entre iterações, se necessário

    finally:
        webcam.release()
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()