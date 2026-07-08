#include <iostream>
#include <cassert>
#include <cmath>
#include <nlohmann/json.hpp>
#include <ai_decision/task_orchestrator.hpp>
#include <ai_decision/semantic_map_manager.hpp>
#include <ai_decision/semantic_navigator.hpp>

namespace ai_decision {

class Phase1SupplementalTest {
public:
    static bool test_replan_logic() {
        std::cout << "\n========== TEST 1: Replan Logic ==========\n";
        
        TaskOrchestrator::Config config;
        config.max_replan_attempts = 2;
        config.max_retry_per_subtask = 1;
        config.enable_auto_replan = true;
        
        TaskOrchestrator orchestrator(config);
        
        std::string plan_json = R"({
            "task_id": "test-001",
            "goal": "测试replan逻辑",
            "subtasks": [
                {"id": 1, "type": "nav_to", "params": {"type": "relative", "target": [1.0, 0.0, 0.0]}, "description": "向前移动1米"},
                {"id": 2, "type": "scan", "params": {}, "description": "扫描环境"},
                {"id": 3, "type": "task_complete", "params": {}, "description": "任务完成"}
            ]
        })";
        
        bool loaded = orchestrator.load_plan(plan_json);
        std::cout << "[TEST] Plan loaded: " << (loaded ? "SUCCESS" : "FAILED") << "\n";
        assert(loaded && "Plan should load successfully");
        
        Subtask* subtask1 = orchestrator.next_subtask();
        assert(subtask1 != nullptr && "Should get first subtask");
        std::cout << "[TEST] Got subtask 1: " << subtask1->type << "\n";
        
        std::cout << "[TEST] Simulating subtask 1 FAILURE...\n";
        orchestrator.mark_failed(subtask1->id, "Navigation failed: obstacle detected", "NAV_FAILED");
        
        std::cout << "[TEST] Checking if should replan...\n";
        bool should_replan = orchestrator.should_replan();
        std::cout << "[TEST] Should replan: " << (should_replan ? "YES" : "NO") << "\n";
        
        if (!should_replan) {
            orchestrator.increment_replan_count();
            std::cout << "[TEST] Incremented replan count to: " << orchestrator.get_replan_count() << "\n";
        }
        
        std::string error_context = orchestrator.get_error_context();
        std::cout << "[TEST] Error context generated:\n" << error_context << "\n";
        
        nlohmann::json context_json = nlohmann::json::parse(error_context);
        assert(context_json["failed_subtasks"].size() == 1 && "Should have 1 failed subtask");
        assert(context_json["failed_subtasks"][0]["type"] == "nav_to" && "Failed subtask should be nav_to");
        
        std::cout << "[TEST] Simulating new plan from LLM (replan)...\n";
        std::string new_plan_json = R"({
            "task_id": "test-001",
            "goal": "测试replan逻辑",
            "subtasks": [
                {"id": 1, "type": "scan", "params": {}, "description": "先扫描环境"},
                {"id": 2, "type": "nav_to", "params": {"type": "relative", "target": [0.5, 0.0, 0.0]}, "description": "向前移动0.5米"},
                {"id": 3, "type": "task_complete", "params": {}, "description": "任务完成"}
            ]
        })";
        
        TaskPlan new_plan = TaskPlan::from_json(nlohmann::json::parse(new_plan_json));
        orchestrator.update_plan_from_replan(new_plan);
        
        std::cout << "[TEST] Plan updated from replan\n";
        
        Subtask* new_subtask = orchestrator.next_subtask();
        assert(new_subtask != nullptr && "Should get new subtask after replan");
        std::cout << "[TEST] Got new subtask after replan: " << new_subtask->type << " - " << new_subtask->description << "\n";
        
        orchestrator.mark_completed(new_subtask->id, SubtaskResult{true, "Scan completed"});
        std::cout << "[TEST] Marked scan as completed\n";
        
        Subtask* next = orchestrator.next_subtask();
        assert(next != nullptr && "Should get next subtask");
        std::cout << "[TEST] Next subtask: " << next->type << "\n";
        
        orchestrator.mark_completed(next->id, SubtaskResult{true, "Nav completed"});
        
        Subtask* last = orchestrator.next_subtask();
        if (last) {
            orchestrator.mark_completed(last->id, SubtaskResult{true, "Task complete"});
        }
        
        bool finished = orchestrator.is_finished();
        std::cout << "[TEST] Task finished: " << (finished ? "YES" : "NO") << "\n";
        
        auto status = orchestrator.get_current_status();
        std::cout << "[TEST] Final status: " << TaskStatus::task_status_to_string(status.status) 
                  << ", progress: " << status.progress_percentage << "%\n";
        
        std::cout << "[TEST] Replan Logic: PASSED ✓\n";
        return true;
    }
    
    static bool test_semantic_map_deduplication() {
        std::cout << "\n========== TEST 2: Semantic Map Deduplication ==========\n";
        
        SemanticMapManager::Config config;
        config.object_merge_distance = 0.5;
        
        SemanticMapManager map_manager(config);
        
        std::cout << "[TEST] Adding first object 'chair' at (1.0, 0.0, 0.0)...\n";
        DetectionResult det1;
        det1.type = "chair";
        det1.confidence = 0.9;
        det1.relative_x = 1.0;
        det1.relative_y = 0.0;
        det1.relative_z = 0.0;
        det1.description = "First chair";
        
        std::string id1 = map_manager.add_object(det1, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] First object ID: " << id1 << "\n";
        
        std::cout << "[TEST] Adding second 'chair' at (1.2, 0.1, 0.0) - distance < 0.5m from first...\n";
        DetectionResult det2;
        det2.type = "chair";
        det2.confidence = 0.95;
        det2.relative_x = 1.2;
        det2.relative_y = 0.1;
        det2.relative_z = 0.0;
        det2.description = "Second chair (should merge)";
        
        std::string id2 = map_manager.add_object(det2, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Second object ID: " << id2 << "\n";
        
        if (id1 == id2) {
            std::cout << "[TEST] IDs are SAME - deduplication WORKED ✓\n";
        } else {
            std::cout << "[TEST] IDs are DIFFERENT - deduplication FAILED ✗\n";
            std::cout << "[TEST] ID1: " << id1 << ", ID2: " << id2 << "\n";
        }
        assert(id1 == id2 && "Objects within 0.5m should share same ID");
        
        std::cout << "[TEST] Adding third 'chair' at (3.0, 0.0, 0.0) - distance > 0.5m...\n";
        DetectionResult det3;
        det3.type = "chair";
        det3.confidence = 0.85;
        det3.relative_x = 3.0;
        det3.relative_y = 0.0;
        det3.relative_z = 0.0;
        det3.description = "Third chair (far away)";
        
        std::string id3 = map_manager.add_object(det3, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Third object ID: " << id3 << "\n";
        
        assert(id3 != id1 && "Far objects should have different ID");
        std::cout << "[TEST] IDs are DIFFERENT - correctly created new object ✓\n";
        
        std::cout << "[TEST] Adding 'table' at (1.1, 0.05, 0.0) - same location but different type...\n";
        DetectionResult det4;
        det4.type = "table";
        det4.confidence = 0.88;
        det4.relative_x = 1.1;
        det4.relative_y = 0.05;
        det4.relative_z = 0.0;
        det4.description = "Table near chair";
        
        std::string id4 = map_manager.add_object(det4, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Table object ID: " << id4 << "\n";
        
        assert(id4 != id1 && "Different type objects should have different ID");
        std::cout << "[TEST] Different type correctly gets new ID ✓\n";
        
        size_t object_count = map_manager.get_object_count();
        std::cout << "[TEST] Total objects in registry: " << object_count << "\n";
        assert(object_count == 3 && "Should have 3 objects (2 chairs: 1 merged + 1 new, 1 table)");
        
        std::string context = map_manager.get_semantic_context();
        std::cout << "[TEST] Semantic context:\n" << context << "\n";
        
        std::cout << "[TEST] Semantic Map Deduplication: PASSED ✓\n";
        return true;
    }
    
    static bool test_invalid_json_handling() {
        std::cout << "\n========== TEST 3: Invalid JSON Handling ==========\n";
        
        TaskOrchestrator orchestrator;
        
        std::cout << "[TEST] Test 3.1: Empty JSON...\n";
        bool result1 = orchestrator.load_plan("");
        std::cout << "[TEST] Empty JSON rejected: " << (!result1 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result1 && "Empty JSON should be rejected");
        
        std::cout << "[TEST] Test 3.2: Malformed JSON...\n";
        bool result2 = orchestrator.load_plan("{invalid json}");
        std::cout << "[TEST] Malformed JSON rejected: " << (!result2 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result2 && "Malformed JSON should be rejected");
        
        std::cout << "[TEST] Test 3.3: JSON with markdown wrapper...\n";
        std::string markdown_json = R"(```json
{
    "task_id": "test-002",
    "goal": "test",
    "subtasks": [
        {"id": 1, "type": "scan", "params": {}, "description": "scan"}
    ]
}
```)";
        bool result3 = orchestrator.load_plan(markdown_json);
        std::cout << "[TEST] Markdown JSON rejected (raw): " << (!result3 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result3 && "Markdown-wrapped JSON should be rejected by orchestrator");
        
        std::cout << "[TEST] Test 3.4: JSON with missing required fields...\n";
        std::string missing_fields = R"({
            "task_id": "test-003",
            "goal": "test"
        })";
        bool result4 = orchestrator.load_plan(missing_fields);
        std::cout << "[TEST] Missing 'subtasks' rejected: " << (!result4 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result4 && "JSON without subtasks should be rejected");
        
        std::cout << "[TEST] Test 3.5: JSON with invalid nav_to params...\n";
        std::string invalid_nav = R"({
            "task_id": "test-004",
            "goal": "test",
            "subtasks": [
                {"id": 1, "type": "nav_to", "params": {}, "description": "invalid nav"}
            ]
        })";
        bool result5 = orchestrator.load_plan(invalid_nav);
        std::cout << "[TEST] Invalid nav_to params rejected: " << (!result5 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result5 && "nav_to without type/target should be rejected");
        
        std::cout << "[TEST] Test 3.6: JSON with duplicate subtask IDs...\n";
        std::string duplicate_ids = R"({
            "task_id": "test-005",
            "goal": "test",
            "subtasks": [
                {"id": 1, "type": "scan", "params": {}, "description": "scan1"},
                {"id": 1, "type": "scan", "params": {}, "description": "scan2"}
            ]
        })";
        bool result6 = orchestrator.load_plan(duplicate_ids);
        std::cout << "[TEST] Duplicate IDs rejected: " << (!result6 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result6 && "Duplicate subtask IDs should be rejected");
        
        std::cout << "[TEST] Test 3.7: JSON with unknown action type...\n";
        std::string unknown_type = R"({
            "task_id": "test-006",
            "goal": "test",
            "subtasks": [
                {"id": 1, "type": "fly_to", "params": {}, "description": "fly"}
            ]
        })";
        bool result7 = orchestrator.load_plan(unknown_type);
        std::cout << "[TEST] Unknown action type rejected: " << (!result7 ? "YES ✓" : "NO ✗") << "\n";
        assert(!result7 && "Unknown action type should be rejected");
        
        std::cout << "[TEST] Test 3.8: Valid JSON should pass...\n";
        std::string valid_json = R"({
            "task_id": "test-007",
            "goal": "valid test",
            "subtasks": [
                {"id": 1, "type": "scan", "params": {}, "description": "scan"},
                {"id": 2, "type": "nav_to", "params": {"type": "relative", "target": [1.0, 0.0, 0.0]}, "description": "move"},
                {"id": 3, "type": "task_complete", "params": {}, "description": "done"}
            ]
        })";
        bool result8 = orchestrator.load_plan(valid_json);
        std::cout << "[TEST] Valid JSON accepted: " << (result8 ? "YES ✓" : "NO ✗") << "\n";
        assert(result8 && "Valid JSON should be accepted");
        
        std::cout << "[TEST] Invalid JSON Handling: PASSED ✓\n";
        return true;
    }
    
    static bool test_nav_goal_calculation() {
        std::cout << "\n========== TEST 4: Nav Goal Calculation ==========\n";
        
        SemanticMapManager map_manager;
        SemanticNavigator navigator(map_manager);
        
        SemanticObject obj;
        obj.id = "test_chair_001";
        obj.type = "chair";
        obj.position_x = 2.0;
        obj.position_y = 1.0;
        obj.position_z = 0.0;
        obj.confidence = 0.95;
        map_manager.add_object(obj);
        std::cout << "[TEST] Added object at Map(2.0, 1.0, 0.0)\n";
        
        std::cout << "[TEST] Test 4.1: Relative nav...\n";
        NavCommand relative_cmd;
        relative_cmd.type = "relative";
        relative_cmd.target = {1.0, 0.5, 90.0};
        
        NavGoal relative_goal = navigator.execute_nav_command(relative_cmd, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Relative nav goal: x=" << relative_goal.x << ", y=" << relative_goal.y 
                  << ", frame=" << relative_goal.target_frame << "\n";
        assert(relative_goal.valid && "Relative nav should be valid");
        assert(relative_goal.target_frame == "base_link" && "Should use base_link frame");
        assert(std::abs(relative_goal.x - 1.0) < 0.01 && "X should be 1.0");
        assert(std::abs(relative_goal.y - 0.5) < 0.01 && "Y should be 0.5");
        std::cout << "[TEST] Relative nav: PASSED ✓\n";
        
        std::cout << "[TEST] Test 4.2: Object nav...\n";
        NavCommand object_cmd;
        object_cmd.type = "object";
        object_cmd.object_id = "test_chair_001";
        
        NavGoal object_goal = navigator.execute_nav_command(object_cmd, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Object nav goal: x=" << object_goal.x << ", y=" << object_goal.y 
                  << ", frame=" << object_goal.target_frame << "\n";
        assert(object_goal.valid && "Object nav should be valid");
        assert(object_goal.target_frame == "map" && "Should use map frame");
        std::cout << "[TEST] Object nav: PASSED ✓\n";
        
        std::cout << "[TEST] Test 4.3: Absolute nav...\n";
        NavCommand absolute_cmd;
        absolute_cmd.type = "absolute";
        absolute_cmd.target = {3.0, 2.0, 0.0};
        
        NavGoal absolute_goal = navigator.execute_nav_command(absolute_cmd, 1.0, 1.0, 0.0);
        std::cout << "[TEST] Absolute nav goal: x=" << absolute_goal.x << ", y=" << absolute_goal.y 
                  << ", frame=" << absolute_goal.target_frame << "\n";
        assert(absolute_goal.valid && "Absolute nav should be valid");
        assert(absolute_goal.target_frame == "map" && "Should use map frame");
        assert(std::abs(absolute_goal.x - 2.0) < 0.01 && "X should be 2.0 (3.0 - 1.0)");
        assert(std::abs(absolute_goal.y - 1.0) < 0.01 && "Y should be 1.0 (2.0 - 1.0)");
        std::cout << "[TEST] Absolute nav: PASSED ✓\n";
        
        std::cout << "[TEST] Test 4.4: Non-existent object nav...\n";
        NavCommand missing_cmd;
        missing_cmd.type = "object";
        missing_cmd.object_id = "non_existent_object";
        
        NavGoal missing_goal = navigator.execute_nav_command(missing_cmd, 0.0, 0.0, 0.0, 0.0);
        std::cout << "[TEST] Missing object nav valid: " << (missing_goal.valid ? "YES" : "NO") << "\n";
        std::cout << "[TEST] Error message: " << missing_goal.error_message << "\n";
        assert(!missing_goal.valid && "Non-existent object should be invalid");
        assert(missing_goal.error_message.find("not found") != std::string::npos && "Should have not found error");
        std::cout << "[TEST] Missing object handling: PASSED ✓\n";
        
        std::cout << "[TEST] Nav Goal Calculation: PASSED ✓\n";
        return true;
    }
    
    static bool run_all_tests() {
        std::cout << "\n";
        std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
        std::cout << "║     PHASE 1 SUPPLEMENTAL TESTS - CORE LOGIC VERIFICATION     ║\n";
        std::cout << "╚══════════════════════════════════════════════════════════════╝\n";
        
        bool all_passed = true;
        
        try {
            test_replan_logic();
        } catch (const std::exception& e) {
            std::cerr << "[TEST] Replan Logic FAILED: " << e.what() << "\n";
            all_passed = false;
        }
        
        try {
            test_semantic_map_deduplication();
        } catch (const std::exception& e) {
            std::cerr << "[TEST] Semantic Map Deduplication FAILED: " << e.what() << "\n";
            all_passed = false;
        }
        
        try {
            test_invalid_json_handling();
        } catch (const std::exception& e) {
            std::cerr << "[TEST] Invalid JSON Handling FAILED: " << e.what() << "\n";
            all_passed = false;
        }
        
        try {
            test_nav_goal_calculation();
        } catch (const std::exception& e) {
            std::cerr << "[TEST] Nav Goal Calculation FAILED: " << e.what() << "\n";
            all_passed = false;
        }
        
        std::cout << "\n";
        std::cout << "╔══════════════════════════════════════════════════════════════╗\n";
        if (all_passed) {
            std::cout << "║              ALL TESTS PASSED ✓                              ║\n";
        } else {
            std::cout << "║              SOME TESTS FAILED ✗                             ║\n";
        }
        std::cout << "╚══════════════════════════════════════════════════════════════╝\n";
        
        return all_passed;
    }
};

} // namespace ai_decision

int main() {
    return ai_decision::Phase1SupplementalTest::run_all_tests() ? 0 : 1;
}
