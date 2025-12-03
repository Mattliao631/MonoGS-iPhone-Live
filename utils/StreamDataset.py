import socket
import struct
import cv2
import numpy as np
import torch
# from gaussian_splatting.utils.graphics_utils import focal2fov
from dataset import BaseDataset

class StreamDataset(BaseDataset):
    """
    Custom UDP Stream Receiver for MonoGS.
    Acts as a server that waits for a custom iOS app to push images via UDP chunks.
    
    Protocol (from your server code):
    - Header (8 bytes): [Frame ID (2)] [Total Chunks (2)] [Chunk Index (2)] [Padding (2)]
    - Payload: JPEG bytes
    
    Output:
    - Image: Tensor [C, H, W] (RGB, normalized 0-1)
    - Depth: None
    - Pose: Identity Matrix (Pure Visual SLAM mode)
    """
    def __init__(self, args, path, config):
        super().__init__(args, path, config)
        
        # 1. Initialize Intrinsics from Config
        # We assume the config file has the correct resolution for the incoming stream
        calib = config["Dataset"]["Calibration"]
        self.width = calib.get("width", 1280)
        self.height = calib.get("height", 720)
        self.fx = calib.get("fx", 1000.0)
        self.fy = calib.get("fy", 1000.0)
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0
        
        # self.fovx = focal2fov(self.fx, self.width)
        # self.fovy = focal2fov(self.fy, self.height)
        
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        )

        # Distortion (Assume undistorted stream from iOS)
        self.disorted = False 
        self.dist_coeffs = np.zeros(5)

        # 2. UDP Server Setup
        self.port = 8080
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Increase OS buffer size to prevent packet drops during high FPS
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
        self.sock.bind(('0.0.0.0', self.port))
        
        # Blocking mode is fine here because the SLAM loop waits for data
        self.sock.settimeout(None) 
        
        print(f"[StreamDataset] UDP Server listening on 0.0.0.0:{self.port}")

        # Reassembly Buffers
        # Structure: { frame_id: { chunk_index: binary_data } }
        self.frame_buffer = {}
        # Structure: { frame_id: total_chunks_expected }
        self.frame_meta = {}

    def __len__(self):
        # Return a large number to keep the SLAM loop running indefinitely
        return 1000000

    def __getitem__(self, idx):
        """
        Blocks until a full frame is received and reassembled.
        Returns: (image_tensor, depth, pose)
        """
        while True:
            try:
                # Receive packet
                # Max UDP safe payload is ~1400, but we use a larger buffer to be safe
                packet, addr = self.sock.recvfrom(4096)
                
                # --- A. Handle Control Signals ---
                if len(packet) < 10:
                    try:
                        msg = packet.decode('utf-8')
                        if msg == "START":
                            print(f"[StreamDataset] Stream started from {addr}")
                            self.frame_buffer.clear()
                            self.frame_meta.clear()
                            continue
                        elif msg == "STOP":
                            print("[StreamDataset] Stream stopped signal received.")
                            continue 
                    except:
                        pass

                # --- B. Parse Header (8 bytes) ---
                if len(packet) < 8:
                    continue
                    
                header = packet[:8]
                payload = packet[8:]
                
                # Unpack: [Frame ID (2)] [Total Chunks (2)] [Chunk Index (2)] [Padding (2)]
                try:
                    frame_id, total_chunks, chunk_index, _ = struct.unpack('>HHHH', header)
                except struct.error:
                    continue
                
                # --- C. Store Chunk ---
                if frame_id not in self.frame_buffer:
                    self.frame_buffer[frame_id] = {}
                    self.frame_meta[frame_id] = total_chunks
                
                self.frame_buffer[frame_id][chunk_index] = payload
                
                # --- D. Check Completion ---
                if len(self.frame_buffer[frame_id]) == total_chunks:
                    # 1. Reassemble
                    chunks = self.frame_buffer[frame_id]
                    # Concatenate chunks in index order (0, 1, 2...)
                    sorted_data = b''.join([chunks[i] for i in range(total_chunks)])
                    
                    # 2. Cleanup
                    del self.frame_buffer[frame_id]
                    del self.frame_meta[frame_id]
                    
                    # Garbage Collection: Remove incomplete old frames if buffer gets too full
                    if len(self.frame_buffer) > 10:
                        sorted_ids = sorted(self.frame_buffer.keys())
                        while len(self.frame_buffer) > 10:
                            old_id = sorted_ids.pop(0)
                            self.frame_buffer.pop(old_id, None)
                            self.frame_meta.pop(old_id, None)

                    # 3. Decode Image (JPEG -> Numpy)
                    np_arr = np.frombuffer(sorted_data, dtype=np.uint8)
                    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) # BGR format
                    
                    if image is None:
                        continue

                    # --- E. Format for MonoGS ---
                    
                    # Convert BGR -> RGB
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Resize if it doesn't match config (Crucial for SLAM intrinsics consistency)
                    if image.shape[0] != self.height or image.shape[1] != self.width:
                        image = cv2.resize(image, (self.width, self.height))

                    # Normalize to 0.0 - 1.0 and convert to Tensor [3, H, W]
                    image_tensor = (
                        torch.from_numpy(image / 255.0)
                        .clamp(0.0, 1.0)
                        .permute(2, 0, 1)
                        .to(device=self.device, dtype=self.dtype)
                    )

                    # Pose: Identity (4x4)
                    # We send Identity because we want MonoGS to calculate the pose itself via visual tracking.
                    pose = torch.eye(4, device=self.device, dtype=self.dtype)
                    
                    # Depth: None (Monocular)
                    depth = None

                    # Return the data packet
                    return image_tensor, depth, pose

            except Exception as e:
                print(f"[StreamDataset] Error receiving frame: {e}")
                continue

if __name__ == "__main__":
    # Simple test to run the StreamDataset and receive frames
    config = {
        "Dataset": {
            "Calibration": {
                "width": 1280,
                "height": 720,
                "fx": 1000.0,
                "fy": 1000.0
            }
        }
    }
    dataset = StreamDataset(None, None, config)
    print("StreamDataset initialized. Waiting for frames...")
    
    for i in range(10):
        img, depth, pose = dataset[i]
        print(f"Received frame {i}: Image shape {img.shape}, Depth: {depth}, Pose:\n{pose}")