import paho.mqtt.client as mqtt


def mqtt_config(BROKER_IP, gate, MQTT_USERNAME, MQTT_PASSWORD):
    """Create, authenticate, connect, and start an MQTT client.

    The caller owns the returned client and must stop its network loop and
    disconnect it when publishing is finished.
    """
    

    # VERSION2 is the callback API provided by paho-mqtt 2.x.
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    # Configure the broker credentials supplied by the caller, if provided.
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

    # Connect using a 60-second keepalive. TLS is not configured here, so the
    # selected port must accept a plain MQTT connection.
    client.connect(BROKER_IP, gate, 60)

    # Run Paho's network processing in the background while the caller works.
    client.loop_start()
    return client

# Notes:

# mqttFC.mqtt_config(BROKER_IP, gate, MQTT_USERNAME, MQTT_PASSWORD) -> call this function to create and start an MQTT client.
# info = client.publish(TOPIC, f"{tens:.2f}") -> publish a message to the specified topic
# info.wait_for_publish() -> block until the message is published
# client.loop_stop() -> stop the network loop when finished
# client.disconnect() -> disconnect the client from the broker