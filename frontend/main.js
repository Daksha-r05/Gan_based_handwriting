document.addEventListener('DOMContentLoaded', () => {
    const textInput = document.getElementById('text-input');
    const charCount = document.getElementById('char-count');
    const generateBtn = document.getElementById('generate-btn');
    const resultsSection = document.getElementById('results-section');
    const galleryGrid = document.getElementById('gallery');

    // Update char count
    textInput.addEventListener('input', (e) => {
        const length = e.target.value.length;
        charCount.textContent = `${length}/30`;
    });

    // Model selection change handler
    const modelRadios = document.querySelectorAll('input[name="model"]');
    modelRadios.forEach(radio => {
        radio.addEventListener('change', (e) => {
            const selectedModel = e.target.value;
            console.log(`Model selected: ${selectedModel}`);

            // Update button text based on model
            const btnText = generateBtn.querySelector('.btn-text');
            if (selectedModel === 'rnn') {
                btnText.textContent = 'Generate with RNN';
            } else {
                btnText.textContent = 'Generate Handwriting';
            }
        });
    });

    // Real generation function using API
    generateBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) return;

        // Get selected model
        const selectedModel = document.querySelector('input[name="model"]:checked').value;

        // Show loading state
        generateBtn.disabled = true;
        generateBtn.querySelector('.loader').style.display = 'block';
        generateBtn.querySelector('.btn-text').textContent = 'Generating...';

        try {
            // Call API with model selection
            const response = await fetch('http://localhost:8000/api/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    text: text,
                    model_type: selectedModel
                })
            });

            const data = await response.json();

            if (data.success) {
                // Clear previous results
                resultsSection.innerHTML = '';

                // Display sentence image
                const sentenceCard = document.createElement('div');
                sentenceCard.className = 'handwriting-card glass';
                sentenceCard.innerHTML = `
                    <span class="card-label">Generated Sentence</span>
                    <img src="${data.sentence_image}" alt="Generated sentence">
                    <div class="card-actions" style="margin-top: 10px; display: flex; gap: 10px">
                        <button class="glass download-btn" style="padding: 8px 16px; font-size: 0.85rem; border-radius: 8px; cursor: pointer; border: none; color: white;">Download</button>
                    </div>
                `;
                resultsSection.appendChild(sentenceCard);

                // Add download functionality
                sentenceCard.querySelector('.download-btn').addEventListener('click', () => {
                    const link = document.createElement('a');
                    link.href = data.sentence_image;
                    link.download = 'handwriting_sentence.png';
                    link.click();
                });

                // Add individual words to gallery
                data.word_images.forEach(wordData => {
                    const item = document.createElement('div');
                    item.className = 'gallery-item glass';
                    item.innerHTML = `<img src="${wordData.image}" alt="${wordData.word}">`;
                    galleryGrid.insertBefore(item, galleryGrid.firstChild);
                });
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to generate handwriting. Make sure the API server is running.');
        }

        // Reset button
        generateBtn.disabled = false;
        generateBtn.querySelector('.loader').style.display = 'none';
        generateBtn.querySelector('.btn-text').textContent = 'Generate Handwriting';
    });

    // Batch Download logic
    const batchDownloadBtn = document.getElementById('batch-download-btn');
    const batchCountInput = document.getElementById('batch-count');

    batchDownloadBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) {
            alert('Please enter some text first.');
            return;
        }

        const count = parseInt(batchCountInput.value) || 50;
        const selectedModel = document.querySelector('input[name="model"]:checked').value;

        // Show loading state
        batchDownloadBtn.disabled = true;
        batchDownloadBtn.querySelector('.loader').style.display = 'block';
        batchDownloadBtn.querySelector('.btn-text').textContent = 'Preparing ZIP...';

        try {
            const response = await fetch('http://localhost:8000/api/generate_batch', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    text: text,
                    model_type: selectedModel,
                    count: count
                })
            });

            if (response.ok) {
                const blob = await response.blob();
                const url = window.URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.style.display = 'none';
                a.href = url;
                a.download = `handwriting_batch_${selectedModel}.zip`;
                document.body.appendChild(a);
                a.click();
                window.URL.revokeObjectURL(url);
            } else {
                const errorData = await response.json();
                alert('Batch generation failed: ' + errorData.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the API. Make sure the server is running.');
        }

        // Reset state
        batchDownloadBtn.disabled = false;
        batchDownloadBtn.querySelector('.loader').style.display = 'none';
        batchDownloadBtn.querySelector('.btn-text').textContent = 'Download Batch (ZIP)';
    });

    // Populate initial gallery with demo message
    const demoMessage = document.createElement('div');
    demoMessage.className = 'gallery-item glass';
    demoMessage.style.display = 'flex';
    demoMessage.style.alignItems = 'center';
    demoMessage.style.justifyContent = 'center';
    demoMessage.style.color = 'var(--text-secondary)';
    demoMessage.style.fontSize = '0.85rem';
    demoMessage.textContent = 'Your generated words will appear here';
    galleryGrid.appendChild(demoMessage);
});
