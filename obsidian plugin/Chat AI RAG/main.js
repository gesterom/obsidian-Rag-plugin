const { Plugin } = require('obsidian');

async function embeddings() {
	const response = await requestUrl( {
		url: 'http://localhost:5000/embedding',
		method: 'POST',
		headers: { 'Content-Type': 'application/json' },
		body: ''
	});
	if (response.status != 200) {
		new Notice("Error with chatbot embedding");
	}else{
		const data = response.json;
		new Notice("New files: " + data.new_files + "\nUpdated files: " + data.updated_files );
	}
};

function processThinkTags(response) {
  // Convert <think> to collapsible sections
  const processed = response.replace(
    /<think>([\s\S]*?)<\/think>/gi, 
    (match, content) => `
<details class="think-block">
  <summary class="think-summary">🧠 Thinking Process</summary>
  <div class="think-content">
	${content.trim()}
  </div>
</details>
  `);
  
  return processed;
}

function prefixNewlines(text) {
    return text.includes('\n') ? text.replace(/\n/g, '\n> ') : text;
}

module.exports = class ChatbotPlugin extends Plugin {
    async onload() {
        console.log("Chatbot plugin loading...!");
		//embeddings();
		
		this.addCommand({
            id: 'chatbot-ask-embedding',
            name: 'Update embeddings',
            callback: embeddings
        });
		
        // Add command to invoke the chatbot
        this.addCommand({
            id: 'chatbot-ask-query',
            name: 'Ask Chatbot Query',
            editorCallback: async (editor, view) => {
                const selectedText = editor.getSelection();
                if (!selectedText) {
                    new Notice("No text selected for the chatbot to process.");
                    return;
                }

                try {
					new Notice("Sending query to the chatbot...");
					
                    const response = await requestUrl( {
						url: 'http://localhost:5000/chat',
                        method: 'GET',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ query: selectedText })
                    });

                    if (response.status != 200) {
                        throw new Error("Error with chatbot request");
                    }

                    const reply = response?.json?.response || "No response from chatbot.";
                    // Replace selected text with chatbot response
                    editor.replaceSelection(reply);

                    new Notice("Chatbot response inserted.");

                } catch (error) {
                    console.error('Error:', error);
                    new Notice("Error: Unable to contact the chatbot.");
                }
            }
        });
		
		 this.addCommand({
            id: 'chatbot-ask-stream_query',
            name: 'Ask Stream Chatbot Query',
            editorCallback: async (editor, view) => {
				const selectedText = editor.getSelection();
				const chat_start = editor.getCursor("from");
				let virtual_cursor_position = editor.getCursor("to");
				console.log(virtual_cursor_position);
				if (!selectedText) {
					new Notice("No text selected for the chatbot to process.");
					return;
				}

				try {
					new Notice("Starting chatbot session...");

					// Create a temporary marker for the response
					const marker = `\n<!-- CHATBOT_${Date.now().format("YYYY-MM-DD HH:mm")} -->\n`;
					editor.replaceSelection(marker);
					
					// Use fetch API for streaming
					const response = await fetch('http://localhost:5000/chat_stream', {
						method: 'POST',
						headers: { 'Content-Type': 'application/json' },
						body: JSON.stringify({ query: selectedText })
					});

					if (!response.ok) throw new Error("Stream error");

					const decoder = new TextDecoder();
					let contextData = null;
					let thinking_flag = false;
					let jsonBuffer = ""; // holds incomplete JSON between chunks
					const processStream = async ({ done, value }) => {
					    if (done) {
							new Notice("Chatbot response complete");
							return;
					    }
						
						try{
							const chunkText = decoder.decode(value, { stream: true });
							jsonBuffer += chunkText;
							while (true) {
								const lineEnd = jsonBuffer.indexOf('\n');
								if (lineEnd === -1) break;

								const line = jsonBuffer.slice(0, lineEnd);
								jsonBuffer = jsonBuffer.slice(lineEnd + 1);

								if (!line.trim()) continue;
								
								const jsonString = line;
								try {
									let { type, data } = JSON.parse(jsonString);
									switch (type) {
										case 'context':
											contextData = data;
											break;
										case 'chunk':
											let processedData = data;
											if (data === "<think>") {
												processedData = "\n> [!NOTE]- Thinking\n> ";
												thinking_flag = true;
											} else if (data === "</think>") {
												processedData = "";
												thinking_flag = false;
											} else if (thinking_flag) {
												processedData = prefixNewlines(data);
											}
											editor.replaceRange(processedData, virtual_cursor_position);
											virtual_cursor_position = editor.offsetToPos(
												editor.posToOffset(virtual_cursor_position) + processedData.length
											);	
											break;
										case 'done':
											if (contextData?.length) {
												const contextBlock = `\n> [!context]- Sources\n${contextData.map(c => `> - [[${c.filename}]]: ${c.text}`).join('\n')}`;
												editor.replaceRange(contextBlock, virtual_cursor_position)    
											};											
										  break;
										case 'error':
											console.log(`Error: ${data}`);
											break;
									}
									// Cut the buffer up to the end of this match for next iteration
								} catch (e) {
								  console.log(`Error : ${e}`);
								  break;
								}
							}
						}finally{
							reader.read().then(processStream); 
						}
					};
					const reader = response.body.getReader();
					reader.read().then(processStream);
				} catch (error) {
					console.error('Error:', error);
					new Notice("Error: Unable to contact the chatbot.");
				}
			}
		});
		
		console.log("Chatbot plugin loaded!");
	}
};