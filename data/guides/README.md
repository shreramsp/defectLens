# Repair-guide library (synthetic)

One short guide per MVTec AD defect type in our four categories (18 guides). **All guides were written for this course project and are synthetic and illustrative.** They are not real manufacturing procedures.

Each guide has the same sections: *What it looks like*, *Likely causes*, *Severity*, *Handling and repair steps* and *Quick inspection checks*. The RAG retriever (`src/defectlens/rag/`) splits the guides into these sections, embeds them and searches them with the describe agent's defect description.

File naming: `<category>__<defect_type>.md`, matching the MVTec folder names.
