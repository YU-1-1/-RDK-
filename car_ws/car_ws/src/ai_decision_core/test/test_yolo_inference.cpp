#include <iostream>
#include <opencv2/opencv.hpp>
#include <ai_decision/yolo_inference_engine.hpp>

int main(int argc, char** argv) {
    std::string model_path = "models/yolov8n.onnx";
    
    if (argc > 1) {
        model_path = argv[1];
    }
    
    std::cout << "======================================" << std::endl;
    std::cout << "YOLO Inference Engine Test" << std::endl;
    std::cout << "======================================" << std::endl;
    std::cout << "Model path: " << model_path << std::endl;
    
    try {
        ai_decision::YoloInferenceEngine::Config config;
        config.model_path = model_path;
        config.input_width = 640;
        config.input_height = 640;
        config.confidence_threshold = 0.5f;
        config.nms_threshold = 0.45f;
        config.use_cuda = false;
        
        std::cout << "\n[1/3] Loading YOLO model..." << std::endl;
        ai_decision::YoloInferenceEngine engine(config);
        
        if (!engine.is_initialized()) {
            std::cerr << "✗ Failed to initialize YOLO engine" << std::endl;
            return 1;
        }
        std::cout << "✓ Model loaded successfully" << std::endl;
        
        std::cout << "\n[2/3] Creating test image..." << std::endl;
        cv::Mat test_image(480, 640, CV_8UC3, cv::Scalar(128, 128, 128));
        
        cv::rectangle(test_image, cv::Point(100, 100), cv::Point(300, 400), 
                     cv::Scalar(0, 255, 0), -1);
        cv::rectangle(test_image, cv::Point(350, 150), cv::Point(550, 350), 
                     cv::Scalar(0, 0, 255), -1);
        cv::circle(test_image, cv::Point(450, 250), 80, cv::Scalar(255, 0, 0), -1);
        
        std::cout << "✓ Test image created (640x480)" << std::endl;
        
        std::cout << "\n[3/3] Running inference..." << std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        
        auto detections = engine.infer(test_image);
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        
        std::cout << "✓ Inference completed in " << duration.count() << " ms" << std::endl;
        std::cout << "  Detections: " << detections.size() << std::endl;
        
        if (!detections.empty()) {
            std::cout << "\nDetected objects:" << std::endl;
            for (const auto& det : detections) {
                std::cout << "  - " << det.class_name 
                         << " (confidence: " << det.confidence << ")"
                         << " at [" << det.bbox_x << ", " << det.bbox_y << "]" 
                         << std::endl;
            }
        } else {
            std::cout << "\nNo objects detected (this is normal for a test image)" << std::endl;
        }
        
        std::cout << "\n======================================" << std::endl;
        std::cout << "Test PASSED ✓" << std::endl;
        std::cout << "======================================" << std::endl;
        
        std::cout << "\nCOCO Classes supported: " << std::endl;
        auto coco_classes = ai_decision::YoloInferenceEngine::get_coco_classes();
        for (size_t i = 0; i < std::min(coco_classes.size(), size_t(10)); ++i) {
            std::cout << "  " << i << ": " << coco_classes[i] << std::endl;
        }
        std::cout << "  ... (total " << coco_classes.size() << " classes)" << std::endl;
        
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "\n✗ Test FAILED: " << e.what() << std::endl;
        return 1;
    }
}
