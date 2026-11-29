# counterVC

Sistema de visão computacional em Python para captura de imagens via webcam USB, segmentação, contagem de objetos, acionamento de servomotor em Raspberry Pi e publicação dos resultados via MQTT.

## Funcionalidades

- **Captura de imagem (`captFC.py`)**: Inicializa a webcam USB (com suporte a V4L2 no Linux/Raspberry Pi e codec MJPG), descarta frames antigos do buffer e salva a imagem capturada.
- **Segmentação (`segmentFC.py`)**: Recorta a faixa horizontal central da imagem (`middle_band_fraction`), aplica desfoque Gaussiano e segmenta com limiarização de Otsu, com opção de salvar contornos.
- **Contagem de objetos (`contFC.py`)**: Realiza a contagem usando separação por *Watershed* (padrão) ou componentes conectados, com filtragem por área mínima, exclusão opcional de objetos na borda e exportação de medições em CSV/JSON.
- **Comunicação MQTT (`mqttFC.py`)**: Conecta ao broker MQTT via `paho-mqtt` (API v2) e publica a contagem de cada iteração no tópico configurado.
- **Controle de servomotor (`inicialize_rasp.py`)**: Orquestra o ciclo completo e aciona o servomotor conectado ao **GPIO 18** (pino físico 12) via `gpiozero` + `pigpio` quando a contagem acumulada atinge 50 itens.

## Pré-requisitos

- Python 3.10+
- Webcam USB
- Broker MQTT acessível na rede
- Para execução com servomotor no Raspberry Pi: daemon `pigpiod` instalado e em execução (`sudo systemctl start pigpiod`)

## Instalação

```bash
git clone https://github.com/NickolasZingari/counterVC.git
cd counterVC
python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuração

Copie o arquivo de exemplo `config.example.json` para `config.json` e ajuste os parâmetros para o seu ambiente:

```bash
cp config.example.json config.json
```

Campos disponíveis em `config.json`:

| Campo | Descrição | Padrão |
| :--- | :--- | :--- |
| `broker_ip` | Endereço IP ou hostname do broker MQTT | `"127.0.0.1"` |
| `topic` | Tópico MQTT para publicação da contagem | `"counter/cont"` |
| `port` | Porta do broker MQTT | `1883` |
| `mqtt_username` | Usuário para autenticação no broker (opcional) | `""` |
| `mqtt_password` | Senha para autenticação no broker (opcional) | `""` |
| `camera_index` | Índice da webcam no sistema | `0` |
| `draw_contours` | Salva imagem com contornos desenhados na segmentação | `true` |
| `exclude_border_objects` | Ignora objetos que tocam as bordas da máscara | `true` |

> **Nota:** `config.json` está listado no `.gitignore` para evitar o envio de credenciais ou endereços internos ao repositório.

## Uso

Com o `config.json` configurado (e o `pigpiod` ativo no Raspberry Pi):

```bash
python inicialize_rasp.py
```

Pressione `Enter` quando solicitado para iniciar o loop de captura, contagem e publicação MQTT.

## Licença

Este projeto está licenciado sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
