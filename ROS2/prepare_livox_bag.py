import argparse
import json
import struct
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from rosbags.rosbag1 import Reader
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore, get_types_from_msg


TOPICS = {
    '/livox/imu': 'sensor_msgs/msg/Imu',
    '/camera/image1/compressed': 'sensor_msgs/msg/CompressedImage',
    '/livox/lidar': 'livox_ros_driver2/msg/CustomMsg',
}
IMAGE = '/camera/image1/compressed'
LIVOX = '/livox/lidar'
LIVOX_ROS1_MD5 = 'e4d6829bdfe657cb6c21a746c86b21a6'


def convert(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    counts = Counter()
    last_stamp = {}
    image_stamps = set()
    duplicates = 0
    types = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(source) as bag:
        connections = [connection for connection in bag.connections if connection.topic in TOPICS]
        if not connections or {connection.topic for connection in connections} != TOPICS.keys():
            raise ValueError('Expected Livox point clouds, IMU and compressed images')
        for connection in connections:
            if connection.msgtype != TOPICS[connection.topic]:
                raise ValueError(f'{connection.topic} has unexpected message type {connection.msgtype}')
            if connection.topic == LIVOX:
                if connection.digest != LIVOX_ROS1_MD5:
                    raise ValueError(f'Unsupported Livox ROS 1 message definition {connection.digest}')
                definition = get_types_from_msg(connection.msgdef.data, connection.msgtype)
                types.register({name: fields for name, fields in definition.items() if name not in types.types})

        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / destination.name
            with Writer(staged, version=8) as writer:
                outputs = {topic: writer.add_connection(topic, msgtype, typestore=types)
                           for topic, msgtype in TOPICS.items()}
                for connection, _, data in bag.messages(connections=connections):
                    topic = connection.topic
                    _, seconds, nanoseconds = struct.unpack_from('<III', data)
                    stamp = seconds * 1_000_000_000 + nanoseconds
                    if stamp <= 0 or nanoseconds >= 1_000_000_000:
                        raise ValueError(f'Invalid header timestamp on {topic}')
                    if topic == IMAGE:
                        if stamp in image_stamps:
                            duplicates += 1
                            continue
                        image_stamps.add(stamp)
                    elif stamp <= last_stamp.get(topic, 0):
                        raise ValueError(f'Non-increasing header timestamps on {topic}')
                    last_stamp[topic] = stamp
                    writer.write(outputs[topic], stamp, types.ros1_to_cdr(data, connection.msgtype))
                    counts[topic] += 1
            if set(counts) != TOPICS.keys():
                raise ValueError('One or more topics in the source bag are empty')
            staged.rename(destination)
    return {'messages': dict(counts), 'duplicate_image_stamps': duplicates}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert a Livox ROS 1 bag to ROS 2 without decoding compressed images')
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.destination), ensure_ascii=False))
