#!/bin/bash

# --- 配置区 ---
# 目标目录，例如你的项目根目录
SOURCE_DIR="/home/czy/aiaa4220"

# 输出的Markdown文件
OUTPUT_FILE="codebase_prompt.md"

# ==============================================================================
# 新增：仅包含（白名单）模式 - 用于筛选【文件内容】
# ==============================================================================
INCLUDE_ONLY_PATTERNS=(
    "*.py" "*.yaml"
)

# ==============================================================================
# 排除（黑名单）模式
# ==============================================================================
# 要排除的目录。此规则对【项目结构图】和【文件内容】两部分都生效。
EXCLUDE_DIRS=(
    "*/node_modules/*" "*/.git/*" "*/dist/*" "*/build/*" "*/.vscode/*" "*/.idea/*"
    "*/__pycache__/*" "*/venv/*" "*/.nuxt/*" "*/diaries/*" "*/runs/*" "*/output*/*"
)

# 要排除的文件类型或文件。
EXCLUDE_FILES=(
    "*.log" "*.tmp" "*.lock" "*.map" "package-lock.json" "yarn.lock" "pnpm-lock.yaml"
    "*.DS_Store" "*.sqlite3" "*.db" "*.png" "*.ico" "*.jpg" "*.jpeg" "*.gif" "*.svg"
    "*.woff" "*.woff2" "*.ttf" "*.eot" "*.pth" "*.npy" "tokenizer.json" "alphagenome_pytorch"
)

# --- END 配置区 ---

# 检查 SOURCE_DIR 是否存在
if [ ! -d "$SOURCE_DIR" ]; then
    echo "错误：源目录 '$SOURCE_DIR' 不存在。"
    exit 1
fi

# 清空或创建输出文件
> "$OUTPUT_FILE"


# --- 1. 生成项目结构图 (手动实现，无需 tree 命令) ---

echo "# 项目结构" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"

# 预处理要排除的目录名
EXCLUDE_NAMES_PATTERN=""
for dir_pattern in "${EXCLUDE_DIRS[@]}"; do
    dir_name_part=$(echo "$dir_pattern" | sed 's|/\*$||; s|^.*/||')
    if [[ -n "$dir_name_part" && "$dir_name_part" != "*" && "$dir_name_part" != "." ]]; then
        if [ -z "$EXCLUDE_NAMES_PATTERN" ]; then
            EXCLUDE_NAMES_PATTERN="$dir_name_part"
        else
            EXCLUDE_NAMES_PATTERN="$EXCLUDE_NAMES_PATTERN|$dir_name_part"
        fi
    fi
done

#
# 手动实现 tree 功能的递归函数
# 参数1: dir_path - 当前要遍历的目录
# 参数2: prefix - 用于绘制树状结构的前缀字符串
#
generate_tree() {
    local dir_path="$1"
    local prefix="$2"
    
    # 使用 find 获取当前目录下一级的所有文件和目录，并排序
    # -mindepth 1 -maxdepth 1 确保只获取当前层级
    # 使用 mapfile 和进程替换来安全地读入数组，以处理含空格的文件名
    local items=()
    while IFS= read -r item; do
        items+=("$item")
    done < <(find "$dir_path" -mindepth 1 -maxdepth 1 | sort)

    local count=${#items[@]}
    local i=0

    for item_path in "${items[@]}"; do
        i=$((i + 1))
        local base_name
        base_name=$(basename "$item_path")

        # 检查是否需要排除这个文件或目录
        if [[ -n "$EXCLUDE_NAMES_PATTERN" && "$base_name" =~ ($EXCLUDE_NAMES_PATTERN) ]]; then
            continue
        fi

        # 判断连接符
        local connector="├── "
        local new_prefix="│   "
        if [ "$i" -eq "$count" ]; then
            connector="└── "
            new_prefix="    " # 4个空格
        fi

        # 判断是目录还是文件，并输出
        if [ -d "$item_path" ]; then
            echo "${prefix}${connector}${base_name}/" >> "$OUTPUT_FILE"
            # 递归调用
            generate_tree "$item_path" "${prefix}${new_prefix}"
        else
            echo "${prefix}${connector}${base_name}" >> "$OUTPUT_FILE"
        fi
    done
}


echo "项目\`$SOURCE_DIR\`的目录结构（已排除如\`node_modules\`等目录）：" >> "$OUTPUT_FILE"
echo "\`\`\`" >> "$OUTPUT_FILE"

# 开始生成目录树
echo "$SOURCE_DIR/" >> "$OUTPUT_FILE"
generate_tree "$SOURCE_DIR" ""

echo "\`\`\`" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"
echo "---" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"


# --- 2. 拼接代码内容 (此部分逻辑保持不变) ---

echo "# 代码内容" >> "$OUTPUT_FILE"
echo "" >> "$OUTPUT_FILE"

# 构建 find 命令
FIND_EXCLUDE_DIRS_CLAUSE=""
for dir_pattern in "${EXCLUDE_DIRS[@]}"; do
    FIND_EXCLUDE_DIRS_CLAUSE+=" -not -path \"$dir_pattern\""
done

if [ ${#INCLUDE_ONLY_PATTERNS[@]} -gt 0 ]; then
    echo "模式：仅拼接匹配 ${INCLUDE_ONLY_PATTERNS[*]} 的文件内容"
    FIND_INCLUDE_CLAUSE=""
    for pattern in "${INCLUDE_ONLY_PATTERNS[@]}"; do
        if [ -z "$FIND_INCLUDE_CLAUSE" ]; then
            FIND_INCLUDE_CLAUSE=" -name \"$pattern\""
        else
            FIND_INCLUDE_CLAUSE+=" -o -name \"$pattern\""
        fi
    done
    FIND_INCLUDE_CLAUSE="\( $FIND_INCLUDE_CLAUSE \)"
    FIND_COMMAND="find \"$SOURCE_DIR\" -type f $FIND_EXCLUDE_DIRS_CLAUSE -a $FIND_INCLUDE_CLAUSE -print0"
else
    echo "模式：拼接所有文件，除了黑名单中的文件和目录"
    FIND_EXCLUDE_FILES_CLAUSE=""
    for file_pattern in "${EXCLUDE_FILES[@]}"; do
        FIND_EXCLUDE_FILES_CLAUSE+=" -not -name \"$file_pattern\""
    done
    FIND_COMMAND="find \"$SOURCE_DIR\" -type f $FIND_EXCLUDE_DIRS_CLAUSE $FIND_EXCLUDE_FILES_CLAUSE -print0"
fi

# 执行 find 命令并拼接文件
eval "$FIND_COMMAND" | while IFS= read -r -d $'\0' file; do
    RELATIVE_PATH="${file#$SOURCE_DIR/}"
    echo "## 文件: \`$RELATIVE_PATH\`" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
    FILE_EXTENSION=$(echo "$RELATIVE_PATH" | awk -F'.' '{if (NF>1) print $NF; else print ""}')
    if [ -n "$FILE_EXTENSION" ]; then
        echo "\`\`\`$FILE_EXTENSION" >> "$OUTPUT_FILE"
    else
        echo "\`\`\`" >> "$OUTPUT_FILE"
    fi
    if [ -r "$file" ]; then
        cat "$file" >> "$OUTPUT_FILE"
    else
        echo "无法读取文件: $file" >> "$OUTPUT_FILE"
    fi
    echo "" >> "$OUTPUT_FILE"
    echo "\`\`\`" >> "$OUTPUT_FILE"
    echo "" >> "$OUTPUT_FILE"
done

echo "Done! 代码已拼接至 '$OUTPUT_FILE'"