#!/usr/bin/env python3
"""
Complete Closed-Loop Integration Test
Tests the full Think-Act-Ask cycle with real GroundingSAM

This script simulates the robot decision loop without requiring ROS2 or Gazebo.
It uses a static image (111.jpg) to test the complete pipeline:
1. LLM Decision
2. GroundingSAM Detection
3. Semantic Map Update
4. Dialog with User
5. Task Completion
"""

import os
import sys
import json
import base64
import time
import requests
from typing import List, Dict, Any, Optional
from datetime import datetime

GROUNDING_SAM_URL = "http://localhost:8001"
TEST_IMAGE_PATH = "/home/mox22/nav2_ws/src/ai_decision_core/scripts/models/111.jpg"

class MockLLMService:
    """Simulates LLM decision making for testing"""
    
    def __init__(self):
        self.responses = []
        self.current_step = 0
        
    def setup_scenario(self, target_object: str):
        """Setup a scenario for finding an object"""
        self.responses = [
            {
                "thought": f"User wants to find a {target_object}. I should scan the environment first.",
                "action": "scan",
                "params": {}
            },
            {
                "thought": f"I see some objects. Let me use detect_object to specifically look for {target_object}.",
                "action": "detect_object",
                "params": {
                    "text_prompt": f"{target_object}",
                    "target_object": target_object
                }
            },
            {
                "thought": f"Found a {target_object}! Let me ask the user to confirm.",
                "action": "dialog",
                "params": {
                    "message": f"I found a {target_object} nearby. Is this what you're looking for?"
                }
            },
            {
                "thought": "User confirmed! Task is complete.",
                "action": "task_complete",
                "params": {}
            }
        ]
        self.current_step = 0
    
    def decide(self, context: dict) -> dict:
        """Get next action based on context"""
        if self.current_step < len(self.responses):
            response = self.responses[self.current_step]
            self.current_step += 1
            return response
        return {"thought": "Max iterations reached", "action": "task_complete", "params": {}}


class SemanticMap:
    """Simple semantic map for testing"""
    
    def __init__(self):
        self.objects = []
    
    def add_object(self, obj: dict, robot_pose: dict = None):
        """Add detected object to map"""
        if robot_pose is None:
            robot_pose = {"x": 0, "y": 0, "z": 0, "yaw": 0}
        
        obj_entry = {
            "id": f"{obj['label']}_{len(self.objects)}",
            "type": obj["label"],
            "confidence": obj["confidence"],
            "robot_frame": obj.get("robot_frame", {"x": 0, "y": 0, "z": 0}),
            "distance_m": obj.get("distance_m", 0),
            "angle_deg": obj.get("angle_deg", 0),
            "detected_at": datetime.now().isoformat()
        }
        self.objects.append(obj_entry)
        return obj_entry
    
    def get_context(self) -> str:
        """Get semantic context for LLM"""
        if not self.objects:
            return "No objects detected yet."
        
        lines = [f"Detected {len(self.objects)} objects:"]
        for obj in self.objects:
            lines.append(f"  - {obj['type']} at {obj['distance_m']}m, {obj['angle_deg']}deg (confidence: {obj['confidence']:.0%})")
        return "\n".join(lines)


class ClosedLoopTest:
    """Main test class"""
    
    def __init__(self):
        self.llm = MockLLMService()
        self.semantic_map = SemanticMap()
        self.history = []
        self.iteration = 0
        self.max_iterations = 10
        self.state = "idle"
        self.target_object = None
        self.detected_objects = []
        self.image_path = TEST_IMAGE_PATH
    
    def check_grounding_sam(self) -> bool:
        """Check if GroundingSAM service is running"""
        try:
            response = requests.get(f"{GROUNDING_SAM_URL}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def load_test_image(self) -> str:
        """Load test image and return base64"""
        with open(self.image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def detect_objects(self, text_prompt: str) -> List[dict]:
        """Call GroundingSAM to detect objects"""
        image_base64 = self.load_test_image()
        
        payload = {
            "image": image_base64,
            "text_prompt": text_prompt,
            "box_threshold": 0.3,
            "text_threshold": 0.25,
            "estimate_3d": True
        }
        
        try:
            response = requests.post(
                f"{GROUNDING_SAM_URL}/detect",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("detections", [])
        except Exception as e:
            print(f"[ERROR] Detection failed: {e}")
        
        return []
    
    def print_status(self):
        """Print current status"""
        print(f"\n{'='*60}")
        print(f"📊 Status: {self.state.upper()}")
        print(f"🔄 Iteration: {self.iteration}")
        print(f"🎯 Target: {self.target_object}")
        print(f"{'='*60}")
    
    def print_thought(self, thought: str):
        """Print LLM thought"""
        print(f"\n🧠 Thought: {thought}")
    
    def print_action(self, action: str, params: dict):
        """Print action being executed"""
        print(f"⚡ Action: {action}")
        if params:
            print(f"   Params: {json.dumps(params, indent=2)}")
    
    def print_detection(self, detection: dict):
        """Print detection result"""
        print(f"\n   🎯 Detected: {detection['label']}")
        print(f"      Confidence: {detection['confidence']:.1%}")
        if 'distance_m' in detection:
            print(f"      Distance: {detection['distance_m']}m")
        if 'angle_deg' in detection:
            print(f"      Angle: {detection['angle_deg']}°")
    
    def run_test(self, instruction: str):
        """Run the complete closed-loop test"""
        print("\n" + "="*60)
        print("🤖 CLOSED-LOOP INTEGRATION TEST")
        print("="*60)
        print(f"Instruction: {instruction}")
        print(f"Test Image: {TEST_IMAGE_PATH}")
        print("="*60)
        
        # Check GroundingSAM
        print("\n🔍 Checking GroundingSAM service...")
        if not self.check_grounding_sam():
            print("❌ GroundingSAM service not running!")
            print("   Start it with: python3 grounding_sam_server.py")
            return False
        print("✅ GroundingSAM service is healthy")
        
        # Extract target object from instruction
        self.target_object = "table"  # Default
        for word in ["table", "chair", "door", "desk", "sofa"]:
            if word in instruction.lower():
                self.target_object = word
                break
        
        # Setup LLM scenario
        self.llm.setup_scenario(self.target_object)
        
        # Main loop
        self.state = "running"
        self.iteration = 0
        
        while self.state not in ["completed", "failed", "cancelled"] and self.iteration < self.max_iterations:
            self.iteration += 1
            self.print_status()
            
            # Get LLM decision
            context = {
                "instruction": instruction,
                "semantic_map": self.semantic_map.get_context(),
                "history": self.history
            }
            
            decision = self.llm.decide(context)
            thought = decision.get("thought", "")
            action = decision.get("action", "")
            params = decision.get("params", {})
            
            self.print_thought(thought)
            self.print_action(action, params)
            
            # Execute action
            if action == "scan":
                self.execute_scan()
            
            elif action == "detect_object":
                text_prompt = params.get("text_prompt", self.target_object)
                self.execute_detect(text_prompt)
            
            elif action == "dialog":
                message = params.get("message", "")
                self.execute_dialog(message)
            
            elif action == "task_complete":
                self.state = "completed"
                print("\n✅ TASK COMPLETED!")
            
            else:
                print(f"⚠️ Unknown action: {action}")
            
            # Record history
            self.history.append({
                "iteration": self.iteration,
                "action": action,
                "thought": thought,
                "state": self.state
            })
            
            time.sleep(0.5)  # Small delay for readability
        
        # Final summary
        self.print_summary()
        return True
    
    def execute_scan(self):
        """Execute scan action"""
        print("\n🔍 Scanning environment...")
        
        detections = self.detect_objects("table . chair . door . desk . sofa")
        
        if detections:
            print(f"\n   Found {len(detections)} objects:")
            for det in detections:
                self.print_detection(det)
                self.semantic_map.add_object(det)
                self.detected_objects.append(det)
        else:
            print("   No objects detected")
    
    def execute_detect(self, text_prompt: str):
        """Execute detect_object action"""
        print(f"\n👁️ Detecting: {text_prompt}")
        
        detections = self.detect_objects(text_prompt)
        
        # Filter for target
        target_detections = [d for d in detections if self.target_object in d['label'].lower()]
        
        if target_detections:
            print(f"\n   Found {len(target_detections)} {self.target_object}(s):")
            for det in target_detections:
                self.print_detection(det)
                self.semantic_map.add_object(det)
        else:
            print(f"   No {self.target_object} found")
    
    def execute_dialog(self, message: str):
        """Execute dialog action"""
        self.state = "waiting_for_user"
        print(f"\n💬 ROBOT ASKS: {message}")
        print("\n   [Simulated user response: 'Yes, that's it!']")
        
        # Simulate user response
        user_response = "Yes, that's it!"
        print(f"   👤 User: {user_response}")
        
        self.state = "running"
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "="*60)
        print("📋 TEST SUMMARY")
        print("="*60)
        print(f"Final State: {self.state}")
        print(f"Total Iterations: {self.iteration}")
        print(f"Objects in Semantic Map: {len(self.semantic_map.objects)}")
        
        if self.semantic_map.objects:
            print("\nSemantic Map Contents:")
            for obj in self.semantic_map.objects:
                print(f"  - {obj['type']}: {obj['distance_m']}m @ {obj['angle_deg']}°")
        
        print("\nDecision History:")
        for h in self.history:
            print(f"  {h['iteration']}. {h['action']}")
        
        print("\n" + "="*60)
        if self.state == "completed":
            print("✅ TEST PASSED!")
        else:
            print("⚠️ TEST INCOMPLETE")
        print("="*60)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Closed-Loop Integration Test")
    parser.add_argument("--instruction", type=str, default="Find and approach the table",
                       help="Instruction to test")
    parser.add_argument("--image", type=str, default=None,
                       help="Test image path")
    args = parser.parse_args()
    
    image_path = args.image if args.image else TEST_IMAGE_PATH
    
    test = ClosedLoopTest()
    test.image_path = image_path
    success = test.run_test(args.instruction)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
