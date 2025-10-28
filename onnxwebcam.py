"""
Road Defect Detection Model Deployment Test Script
Optimized for Raspberry Pi 5 with Pi Camera/USB Camera

This script performs real-time inference using a trained ONNX model
to detect 4 types of road defects: Cracks, Potholes, Raveling, and FRM.

Run Script : 

# Using camera
python onnxwebcam.py --model path/to/your/model.onnx

# Using video file
python onnxwebcam.py --model path/to/your/model.onnx --source video.mp4

# Adjust confidence threshold
python onnxwebcam.py --model path/to/model.onnx --conf 0.7

# Test camera only
python onnxwebcam.py --test-camera

python onnxwebcamonnxwebcam.py --model /home/rasp/ROAD_MONITERING_PI/models/yolov8n640.onnx

"""

import cv2
import onnxruntime as ort
import numpy as np
import time
import argparse
from collections import deque
import os
import subprocess

class RoadDefectDetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.5):
        """
        Initialize the Road Defect Detector
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Class names for road defects
        self.class_names = ['Cracks', 'Potholes', 'Raveling', 'FRM']
        
        # Colors for each class (BGR format)
        self.colors = [
            (0, 255, 0),    # Green - Cracks
            (0, 0, 255),    # Red - Potholes  
            (255, 255, 0),  # Cyan - Raveling
            (255, 0, 255)   # Magenta - FRM
        ]
        
        # Initialize ONNX Runtime session
        self.initialize_model(model_path)
        
        # For FPS calculation
        self.fps_queue = deque(maxlen=30)
        self.prev_time = time.time()
        
    def initialize_model(self, model_path):
        """
        Initialize ONNX model session and get model information
        """
        try:
            # Create inference session
            providers = ['CPUExecutionProvider']
            self.session = ort.InferenceSession(model_path, providers=providers)
            
            # Get model input information
            self.input_name = self.session.get_inputs()[0].name
            input_shape = self.session.get_inputs()[0].shape
            
            # Model expects input in format: [batch_size, channels, height, width]
            self.input_height = input_shape[2]
            self.input_width = input_shape[3]
            self.channels = input_shape[1]
            
            print(f"Model loaded successfully:")
            print(f"  Input shape: {input_shape}")
            print(f"  Input name: {self.input_name}")
            print(f"  Classes: {self.class_names}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise


    def check_system_camera_status(self):
        """
        Check system-level camera status and permissions
        """
        print("\n" + "="*60)
        print("SYSTEM CAMERA DIAGNOSTICS")
        print("="*60)
        
        # Check video devices
        print("\n1. Checking video devices:")
        try:
            result = subprocess.run(['ls', '-la', '/dev/video*'], capture_output=True, text=True)
            print(result.stdout)
        except Exception as e:
            print(f"Error checking video devices: {e}")
        
        # Check user groups
        print("\n2. Checking user groups:")
        try:
            result = subprocess.run(['groups'], capture_output=True, text=True)
            print(f"User groups: {result.stdout}")
        except Exception as e:
            print(f"Error checking groups: {e}")
        
        # Check camera modules
        print("\n3. Checking camera modules:")
        try:
            result = subprocess.run(['vcgencmd', 'get_camera'], capture_output=True, text=True)
            print(f"Camera status: {result.stdout}")
        except Exception as e:
            print(f"Error checking camera modules: {e}")
        
        # Check USB devices
        print("\n4. Checking USB devices:")
        try:
            result = subprocess.run(['lsusb'], capture_output=True, text=True)
            print(result.stdout)
        except Exception as e:
            print(f"Error checking USB devices: {e}")
        
        print("="*60)

    def initialize_camera_robust(self, source):
        """
        Robust camera initialization with multiple strategies
        """
        if source != '0':
            # For video files
            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                print(f"? Video file opened: {source}")
                return cap
            else:
                print(f"? Cannot open video file: {source}")
                return None

        print("?? Initializing camera with robust methods...")

        # Strategy 1: Try different OpenCV backends with specific settings
        backends = [
            (cv2.CAP_V4L2, "V4L2 Backend"),
            (cv2.CAP_ANY, "Any Backend")
        ]
        
        for backend, backend_name in backends:
            print(f"\nTrying {backend_name}...")
            
            for camera_index in [0, 1, 2]:
                print(f"  Testing camera index {camera_index}...")
                
                try:
                    # Open camera with specific backend
                    cap = cv2.VideoCapture(camera_index, backend)
                    
                    if cap.isOpened():
                        print(f"    Camera {camera_index} opened, testing frame read...")
                        
                        # Try multiple times to read frame with different settings
                        for attempt in range(5):
                            # Set different properties for each attempt
                            if attempt == 0:
                                # Default settings
                                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                                cap.set(cv2.CAP_PROP_FPS, 30)
                            elif attempt == 1:
                                # Lower resolution
                                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                                cap.set(cv2.CAP_PROP_FPS, 15)
                            elif attempt == 2:
                                # Different format
                                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                            elif attempt == 3:
                                # Even lower resolution
                                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)
                                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)
                            elif attempt == 4:
                                # Try without setting properties
                                pass
                            
                            # Try to read frame with small delay
                            time.sleep(0.1)
                            ret, frame = cap.read()
                            
                            if ret and frame is not None:
                                print(f"    ? SUCCESS: Camera {camera_index} working with {backend_name}")
                                print(f"    Frame shape: {frame.shape}")
                                return cap
                            else:
                                print(f"    Attempt {attempt + 1}: Cannot read frame")
                        
                        # If we get here, camera opened but can't read frames
                        print(f"    ? Camera {camera_index} opened but cannot read frames after multiple attempts")
                        cap.release()
                        
                    else:
                        print(f"    Cannot open camera {camera_index}")
                        
                except Exception as e:
                    print(f"    Error with camera {camera_index}: {e}")
                    if 'cap' in locals():
                        cap.release()

        # Strategy 2: Try using libcamera if available (for Pi Camera)
        print("\nTrying libcamera approach...")
        try:
            # Test if libcamera is available
            result = subprocess.run(['which', 'libcamera-hello'], capture_output=True, text=True)
            if result.returncode == 0:
                print("  libcamera detected, trying to use Pi Camera...")
                # We can use libcamera-vid and pipe to OpenCV
                cap = self.initialize_picamera_libcamera()
                if cap:
                    return cap
        except Exception as e:
            print(f"  libcamera approach failed: {e}")
        
        return None

    def initialize_picamera_libcamera(self):
        """
        Initialize Pi Camera using libcamera (alternative approach)
        """
        try:
            # This is a more advanced approach using libcamera
            # For now, we'll use a simple test
            print("  Testing Pi Camera with libcamera...")
            result = subprocess.run(['libcamera-hello', '--timeout', '100'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print("  ? Pi Camera is working with libcamera")
                print("  Note: For production, use libcamera-vid with OpenCV pipeline")
            else:
                print("  ? Pi Camera test failed")
        except Exception as e:
            print(f"  Pi Camera test error: {e}")
        
        return None

    def test_camera_simple(self):
        """
        Simple camera test that works on most systems
        """
        print("\n" + "="*50)
        print("SIMPLE CAMERA TEST")
        print("="*50)
        
        # First, run system diagnostics
        self.check_system_camera_status()
        
        print("\nTesting basic camera access...")
        
        for i in range(3):
            print(f"\nTesting camera {i}:")
            cap = cv2.VideoCapture(i)
            
            if not cap.isOpened():
                print(f"  ? Cannot open camera {i}")
                continue
                
            # Set basic properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Try to read frame with timeout
            start_time = time.time()
            while time.time() - start_time < 3:  # 3 second timeout
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"  ? Camera {i} is WORKING!")
                    print(f"  Frame shape: {frame.shape}")
                    cap.release()
                    return i, frame.shape
                time.sleep(0.1)
            
            print(f"  ? Camera {i} opened but cannot read frames")
            cap.release()

        print("\n? No working cameras found.")
        return None, None

    def preprocess_frame(self, frame):
        """
        Preprocess input frame for model inference
        """
        # Get original dimensions
        original_height, original_width = frame.shape[:2]
        
        # Resize frame to model input size
        resized = cv2.resize(frame, (self.input_width, self.input_height))
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values to [0, 1]
        normalized = rgb_frame.astype(np.float32) / 255.0
        
        # Transpose to [channels, height, width] and add batch dimension
        input_tensor = normalized.transpose(2, 0, 1)
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        return input_tensor, original_width, original_height
    
    def non_max_suppression(self, boxes, scores, iou_threshold):
        """
        Apply Non-Maximum Suppression to remove overlapping boxes
        """
        if len(boxes) == 0:
            return []

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def postprocess_output(self, outputs, original_width, original_height):
        """
        Process model outputs to extract detections - YOLOv8 compatible
        """
        detections = []

        try:
            # YOLOv8 output format: [1, 84, 8400]
            output = outputs[0]
            
            # Transpose to [1, 8400, 84]
            output = output.transpose(0, 2, 1)
            output = output[0]  # Remove batch dimension
            
            # Extract boxes and scores
            boxes = output[:, :4]  # [x_center, y_center, width, height]
            scores = output[:, 4:]
            
            # Get max confidence and class ID
            max_scores = np.max(scores, axis=1)
            class_ids = np.argmax(scores, axis=1)
            
            # Filter by confidence
            confidence_mask = max_scores > self.conf_threshold
            boxes = boxes[confidence_mask]
            max_scores = max_scores[confidence_mask]
            class_ids = class_ids[confidence_mask]
            
            if len(boxes) == 0:
                return detections
            
            # Convert center format to corner format
            x_center = boxes[:, 0]
            y_center = boxes[:, 1]
            width = boxes[:, 2]
            height = boxes[:, 3]
            
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            
            boxes_corners = np.column_stack([x1, y1, x2, y2])
            
            # Apply NMS
            keep_indices = self.non_max_suppression(boxes_corners, max_scores, self.iou_threshold)
            
            # Scale boxes to original size
            scale_x = original_width / self.input_width
            scale_y = original_height / self.input_height
            
            for idx in keep_indices:
                x1, y1, x2, y2 = boxes_corners[idx]
                confidence = max_scores[idx]
                class_id = class_ids[idx]
                
                # Scale coordinates
                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)
                
                # Ensure within bounds
                x1 = max(0, min(x1, original_width - 1))
                y1 = max(0, min(y1, original_height - 1))
                x2 = max(0, min(x2, original_width - 1))
                y2 = max(0, min(y2, original_height - 1))
                
                detections.append([x1, y1, x2, y2, confidence, class_id])

        except Exception as e:
            print(f"Error in postprocessing: {e}")
        
        return detections
    
    def calculate_fps(self):
        """
        Calculate current FPS
        """
        current_time = time.time()
        fps = 1.0 / (current_time - self.prev_time)
        self.prev_time = current_time
        
        self.fps_queue.append(fps)
        return np.mean(self.fps_queue)
    
    def draw_detections(self, frame, detections):
        """
        Draw bounding boxes and labels on the frame
        """
        for detection in detections:
            x1, y1, x2, y2, confidence, class_id = detection
            
            if class_id >= len(self.class_names):
                continue
                
            class_name = self.class_names[class_id]
            color = self.colors[class_id % len(self.colors)]
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Create label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Draw label background
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def process_frame(self, frame):
        """
        Process a single frame through the detection pipeline
        """
        input_tensor, original_width, original_height = self.preprocess_frame(frame)
        
        start_time = time.time()
        try:
            outputs = self.session.run(None, {self.input_name: input_tensor})
            inference_time = time.time() - start_time
            
            detections = self.postprocess_output(outputs, original_width, original_height)
            result_frame = self.draw_detections(frame.copy(), detections)
            
            fps = self.calculate_fps()
            
            # Add overlays
            cv2.putText(result_frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result_frame, f"Inference: {inference_time*1000:.1f}ms", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(result_frame, f"Detections: {len(detections)}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            return result_frame, detections, fps
            
        except Exception as e:
            print(f"Inference error: {e}")
            return frame, [], 0

def fix_camera_permissions():
    """
    Attempt to fix camera permissions automatically
    """
    print("\n" + "="*50)
    print("ATTEMPTING TO FIX CAMERA PERMISSIONS")
    print("="*50)
    
    try:
        # Add user to video group
        print("Adding user to video group...")
        subprocess.run(['sudo', 'usermod', '-a', '-G', 'video', os.getenv('USER')], check=True)
        
        # Reload udev rules
        print("Reloading udev rules...")
        subprocess.run(['sudo', 'udevadm', 'control', '--reload-rules'], check=True)
        subprocess.run(['sudo', 'udevadm', 'trigger'], check=True)
        
        print("? Permissions fixed. Please logout and login again, or reboot.")
        
    except Exception as e:
        print(f"? Could not fix permissions automatically: {e}")
        print("Please run manually: sudo usermod -a -G video $USER")

def main():
    """Main function to run the road defect detection pipeline"""
    parser = argparse.ArgumentParser(description='Road Defect Detection using ONNX Model')
    parser.add_argument('--model', type=str, required=True, help='Path to ONNX model file')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for camera, or path to video file)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for NMS')
    parser.add_argument('--test-camera', action='store_true', help='Test camera access only')
    parser.add_argument('--fix-permissions', action='store_true', help='Attempt to fix camera permissions')
    
    args = parser.parse_args()
    
    # Fix permissions if requested
    if args.fix_permissions:
        fix_camera_permissions()
        return
    
    try:
        # Initialize detector
        print("Initializing Road Defect Detector...")
        detector = RoadDefectDetector(args.model, args.conf, args.iou)
        
        # Test camera only if requested
        if args.test_camera:
            detector.test_camera_simple()
            return
        
        # Initialize camera
        print("Opening camera...")
        cap = detector.initialize_camera_robust(args.source)
        
        if cap is None:
            print("? Could not open camera. Running diagnostics...")
            detector.test_camera_simple()
            print("\n?? TROUBLESHOOTING TIPS:")
            print("1. Run with --test-camera for detailed diagnostics")
            print("2. Run with --fix-permissions to fix camera permissions")
            print("3. Try a different USB port for USB cameras")
            print("4. For Pi Camera: sudo raspi-config ? Interface Options ? Camera ? Enable")
            print("5. Reboot after making changes")
            return
        
        print("? Camera initialized successfully!")
        print("Starting detection... Press 'q' to quit, 'p' to pause")
        
        paused = False
        frame_count = 0
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("? Error reading frame from camera")
                    break
                
                frame_count += 1
                
                # Process frame
                processed_frame, detections, fps = detector.process_frame(frame)
                
                # Display frame
                cv2.imshow('Road Defect Detection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print("?? Paused" if paused else "?? Resumed")

    except KeyboardInterrupt:
        print("\n?? Interrupted by user")
    except Exception as e:
        print(f"? Error: {e}")
    finally:
        # Clean up - only if cap exists and was opened
        if 'cap' in locals() and cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("? Cleanup completed")

if __name__ == "__main__":
    main()
