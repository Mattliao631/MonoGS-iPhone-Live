import cv2
import torch
import numpy as np
import argparse
import sys
import time

# Import your class
from utils.dataset import NeRFCaptureStream

def test_stream():
    print("--- Starting NeRFCapture Stream Test ---")
    
    # 1. Mock the Arguments object
    # The dataset class expects 'args' but mostly ignores it for this class
    args = argparse.Namespace()

    # 2. Mock the Config dictionary
    # This must match the structure your NeRFCaptureStream.__init__ expects
    mock_config = {
        "Dataset": {
            "type": "NeRF_Capture",
            "Calibration": {
                "width": 1280,  # Default iPhone resolution
                "height": 720,
                "fx": 1000.0,
                "fy": 1000.0,
                "cx": 640.0,
                "cy": 360.0,
                "distorted": False
            }
        }
    }

    print("1. Initializing Dataset Class...")
    try:
        # Instantiate the dataset
        dataset = NeRFCaptureStream(args, path="", config=mock_config)
        print("   Success! Dataset object created.")
    except Exception as e:
        print(f"   Failed to init dataset: {e}")
        return

    print("2. Starting Receive Loop...")
    print("   Open your iPhone app now and connect.")
    print("   Press 'q' in the window to stop.")

    # 3. Consumption Loop
    # We treat the dataset like an infinite iterator
    idx = 0
    try:
        while True:
            # This line BLOCKS until a frame arrives from the iPhone
            # It returns: image_tensor, depth_tensor, pose_tensor
            start_time = time.time()
            data = dataset[idx] 
            
            image_tensor, depth_tensor, pose_tensor = data
            
            # --- Visualization Logic ---
            
            # Convert PyTorch Tensor (C, H, W) -> NumPy (H, W, C) for OpenCV
            # Tensor is 0.0-1.0, OpenCV needs 0-255 uint8
            img_np = (image_tensor.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            
            # Convert RGB to BGR (OpenCV standard)
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # Optional: Visualize Depth if available
            if depth_tensor is not None:
                # Depth is usually float meters. Normalize for visualization.
                d_np = depth_tensor.cpu().numpy()
                d_vis = (d_np / d_np.max() * 255).astype(np.uint8)
                d_vis = cv2.applyColorMap(d_vis, cv2.COLORMAP_JET)
                
                # Stack Image and Depth side-by-side
                # Resize depth to match image height if needed
                if d_vis.shape[:2] != img_np.shape[:2]:
                    d_vis = cv2.resize(d_vis, (img_np.shape[1], img_np.shape[0]))
                
                combined = np.hstack((img_np, d_vis))
                cv2.imshow("NeRF Capture Stream (RGB + Depth)", combined)
            else:
                cv2.imshow("NeRF Capture Stream (RGB)", img_np)

            # Print Pose data to verify it's changing
            # Pose is [4, 4] matrix
            pos_x = pose_tensor[0, 3].item()
            pos_y = pose_tensor[1, 3].item()
            pos_z = pose_tensor[2, 3].item()
            print(f"Frame {idx}: Pos({pos_x:.2f}, {pos_y:.2f}, {pos_z:.2f}) - {1.0/(time.time()-start_time):.1f} FPS")

            idx += 1
            
            # Handle Exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nError during loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    test_stream()
