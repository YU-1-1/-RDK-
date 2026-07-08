# 手动测试剧本：寻找黄色防爆高压配电装置

## 场景概述
用户指令：**"扫描四周，寻找一个黄色防爆高压配电装置"**

机器人执行流程：search → explore → dialog(选择) → goto → dialog(确认) → task_complete

---

## 关键理解：思维链的含义

**思维链(thought) = 执行当前动作的决策理由**

- 不是"执行完之后的结果分析"
- 而是"为什么我现在要执行这个动作"
- 包含：目标分析 → 现状分析 → 决策逻辑 → 参数确定

---

## 步骤1：执行Search扫描

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "search", "thought": "决策执行search动作。理由：1.用户目标是\"寻找黄色防爆高压配电装置\"。2.当前Memory为空，无任何已知物体信息。3.用户指令包含\"扫描四周\"，明确要求先进行环境感知。4.最佳策略：在当前位置执行360度扫描(search)，获取周围物体信息并更新语义地图。参数：target=\"yellow explosion-proof high-voltage power distribution device\"，scan_360=true。"}'
```

---

## 步骤2：执行Explore探索

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "explore", "thought": "决策执行explore动作。理由：1.search动作已完成，Memory中未发现匹配\"yellow explosion-proof high-voltage power distribution device\"的物体。2.当前区域覆盖率仅约35%，存在大量未探索的未知区域。3.目标物体很可能位于未探索区域中。4.根据GOAL COMPARISON规则：目标未满足，需要继续搜索。5.最佳策略：执行explore自主探索，导航至未知边界区域并自动扫描。参数：target=\"yellow explosion-proof high-voltage power distribution device\"，frontier_id=0。"}'
```

---

## 步骤3：执行Dialog询问用户选择

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "dialog", "thought": "决策执行dialog动作。理由：1.explore动作已完成，Memory中发现2个匹配\"yellow explosion-proof high-voltage power distribution device\"的物体：物体A(位置x=3.2,y=1.5)和物体B(位置x=5.8,y=2.1)。2.用户原始描述\"黄色防爆高压配电装置\"是通用描述，两个物体都完全匹配所有属性，无法自动区分。3.根据DISAMBIGUATION规则：当Memory中存在多个匹配且用户描述不够具体时，必须使用dialog询问用户选择。4.决策：触发dialog，向用户展示两个选项并请求明确选择。"}'
```

### Dialog推送（带图片）
```bash
python3 -c "
import base64, json
with open('/home/fjj/car_ws/src/ai_decision_core/scripts/detection_output/20260602_173418_mask.jpg', 'rb') as f:
    img = base64.b64encode(f.read()).decode()
print(json.dumps({'message': '语义地图中发现了两个黄色防爆高压配电装置：\n【第一个】位于坐标(3.2, 1.5)，距离当前位置约2.5米\n【第二个】位于坐标(5.8, 2.1)，距离当前位置约4.2米\n\n请选择您需要靠近哪一个？', 'image': img}))
" > /tmp/dialog_select.json

curl -X POST http://localhost:5274/v1/manual/dialog \
  -H "Content-Type: application/json" \
  -d @/tmp/dialog_select.json
```

---

## 步骤4：执行Goto导航（用户选择"靠近第二个"）

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "goto", "thought": "决策执行goto动作。理由：1.用户通过dialog明确选择\"靠近第二个\"，消除了歧义。2.Memory中第二个配电装置位于坐标(5.8, 2.1)。3.用户原始目标是\"寻找并靠近黄色防爆高压配电装置\"，现已明确具体目标。4.根据OBJECTIVE ORIENTATION规则：用户已指定唯一目标，执行goto导航至该位置。参数：使用Mode B语义导航，目标=\"第二个黄色防爆高压配电装置\"，坐标x=5.8,y=2.1。"}'
```

---

## 步骤5：执行Dialog确认任务完成

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "dialog", "thought": "决策执行dialog动作。理由：1.goto动作已完成，已成功到达第二个黄色防爆高压配电装置位置(5.8, 2.1)。2.用户原始目标\"寻找黄色防爆高压配电装置\"已100%满足：找到目标并靠近指定物体。3.根据ANTI-OSCILLATION COMPLETION WORKFLOW规则：目标满足且上一个动作不是dialog时，应使用dialog询问用户是否还有其他需求，避免直接结束导致用户无法追加指令。"}'
```

### Dialog推送
```bash
curl -X POST http://localhost:5274/v1/manual/dialog \
  -H "Content-Type: application/json" \
  -d '{"message": "已成功到达第二个黄色防爆高压配电装置位置。任务目标\"寻找黄色防爆高压配电装置\"已完成。请问还有其他需要吗？"}'
```

---

## 步骤6：执行Task Complete（用户确认"完成"）

### 状态设置
```bash
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "completed", "action": "task_complete", "thought": "决策执行task_complete动作。理由：1.用户通过dialog明确表示\"完成\"，无新任务指令。2.原始任务目标\"寻找黄色防爆高压配电装置\"已完全满足：通过search→explore→dialog→goto决策链，成功找到并靠近用户指定的第二个配电装置。3.根据ANTI-OSCILLATION规则：用户确认结束且无新目标时，直接执行task_complete结束会话，不再使用dialog。"}'
```

---

## 快速执行脚本

```bash
#!/bin/bash
# 手动测试剧本执行脚本

echo "=== 步骤1: 执行Search ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "search", "thought": "决策执行search。理由：1.用户目标\"寻找黄色防爆高压配电装置\"。2.Memory为空，需先扫描。3.用户指令含\"扫描四周\"。4.策略：360度扫描获取环境信息。"}'
sleep 3

echo "=== 步骤2: 执行Explore ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "explore", "thought": "决策执行explore。理由：1.search完成，Memory未发现目标。2.覆盖率仅35%，有大量未知区域。3.目标可能在未知区域。4.策略：自主探索未知边界。"}'
sleep 3

echo "=== 步骤3: 执行Dialog询问选择 ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "dialog", "thought": "决策执行dialog。理由：1.explore完成，发现2个匹配目标：物体A(3.2,1.5)和物体B(5.8,2.1)。2.用户描述通用，无法自动区分。3.根据DISAMBIGUATION规则：多匹配时必须询问用户。"}'
sleep 1

python3 -c "
import base64, json
with open('/home/fjj/car_ws/src/ai_decision_core/scripts/detection_output/20260602_173418_mask.jpg', 'rb') as f:
    img = base64.b64encode(f.read()).decode()
print(json.dumps({'message': '发现两个黄色防爆高压配电装置：\n【第一个】(3.2, 1.5)\n【第二个】(5.8, 2.1)\n请选择靠近哪一个？', 'image': img}))
" > /tmp/dialog_select.json

curl -X POST http://localhost:5274/v1/manual/dialog \
  -H "Content-Type: application/json" \
  -d @/tmp/dialog_select.json
sleep 5

echo "=== 步骤4: 执行Goto（用户选择第二个） ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "goto", "thought": "决策执行goto。理由：1.用户选择\"靠近第二个\"，消除歧义。2.第二个配电装置位于(5.8, 2.1)。3.目标明确，执行导航。"}'
sleep 3

echo "=== 步骤5: 执行Dialog确认完成 ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "executing", "action": "dialog", "thought": "决策执行dialog。理由：1.goto完成，到达目标位置。2.原始目标100%满足。3.根据ANTI-OSCILLATION规则：目标满足时询问是否有其他需求。"}'
sleep 1

curl -X POST http://localhost:5274/v1/manual/dialog \
  -H "Content-Type: application/json" \
  -d '{"message": "已到达第二个黄色防爆高压配电装置。任务完成，还有其他需要吗？"}'
sleep 5

echo "=== 步骤6: 执行Task Complete ==="
curl -X POST http://localhost:5274/v1/manual/status \
  -H "Content-Type: application/json" \
  -d '{"status": "completed", "action": "task_complete", "thought": "决策执行task_complete。理由：1.用户确认\"完成\"，无新任务。2.原始目标完全满足。3.根据规则：用户确认结束时直接执行task_complete。"}'

echo "=== 剧本执行完毕 ==="
```

---

## 使用说明

1. 启动Web服务器：
```bash
cd /home/fjj/car_ws && source install/setup.bash && python3 src/ai_decision_web/ai_decision_web/web_server.py
```

2. 在浏览器打开 `http://<IP>:5274`

3. 执行上述脚本或逐条执行命令

4. 观察Web界面中的状态变化和Dialog弹出

---

## 思维链正确格式说明

每个动作的思维链应包含：

1. **现状分析**：当前Memory状态、上一个动作结果
2. **目标对比**：用户目标 vs 当前状态
3. **规则引用**：引用control_prompt.txt中的决策规则
4. **决策结论**：为什么选择这个动作
5. **参数确定**：动作参数如何确定

**错误示例**（结果分析）：
``"Search完成结果分析：Memory中未发现目标..."`` ❌

**正确示例**（决策理由）：
``"决策执行explore。理由：1.search已完成但未找到目标。2.覆盖率低。3.需要继续搜索..."`` ✓