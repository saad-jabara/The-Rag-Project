# 🚀 Deploying RAG AI Assistant to Render

## Prerequisites
- GitHub account with the repository: https://github.com/saad-jabara/The-Rag-Project
- Render account (sign up at https://render.com)
- OpenAI API key

## Deployment Steps

### 1. Connect GitHub to Render
1. Log in to your Render dashboard at https://dashboard.render.com
2. Click "New +" and select "Web Service"
3. Connect your GitHub account if not already connected
4. Select the repository: `saad-jabara/The-Rag-Project`
5. Use branch: `main`

### 2. Configure Service Settings
The render.yaml file will automatically configure most settings, but verify:
- **Name**: `rag-ai-assistant` (or your preferred name)
- **Environment**: `Python`
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
- **Instance Type**: Choose Free or your preferred plan

### 3. Set Environment Variables
**IMPORTANT**: You must set your OpenAI API key in Render:

1. In your Render service dashboard, go to "Environment"
2. Add the following environment variable:
   - **Key**: `OPENAI_API_KEY`
   - **Value**: Your OpenAI API key (starting with `sk-...`)

### 4. Deploy
1. Click "Create Web Service"
2. Render will automatically:
   - Clone your repository
   - Install dependencies
   - Start your Streamlit app
3. Deployment takes 5-10 minutes

### 5. Access Your App
- Once deployed, you'll get a URL like: `https://rag-ai-assistant.onrender.com`
- The app may take 30-60 seconds to load on first visit (cold start)

## Important Files for Deployment

### Files Already Configured:
- ✅ `requirements.txt` - Python dependencies (cleaned, no ChromaDB)
- ✅ `render.yaml` - Render configuration
- ✅ `runtime.txt` - Python version (3.11.0)
- ✅ `app.py` - Main application (ChatGPT-style UI)
- ✅ `.env` - NOT deployed (API key set via Render dashboard)

## Latest Commit Info
- **Commit Hash**: `f418126383522444b95c6b9098b247b378bbcad0`
- **Message**: "Major RAG System Update - Complete UI Overhaul & ChromaDB Fix"

## Troubleshooting

### If deployment fails:
1. Check build logs in Render dashboard
2. Verify all dependencies in requirements.txt
3. Ensure Python version compatibility

### If app doesn't load:
1. Check environment variables are set correctly
2. Look at service logs in Render dashboard
3. Verify start command is correct

### Free Tier Limitations:
- Render free tier services spin down after 15 minutes of inactivity
- First load after spin-down takes 30-60 seconds
- Consider upgrading for always-on service

## Security Notes
- Never commit your API key to GitHub
- Always use environment variables for sensitive data
- The .env file is gitignored and won't be deployed

## Support
For issues with:
- The app itself: Check https://github.com/saad-jabara/The-Rag-Project
- Render deployment: Check https://render.com/docs
- OpenAI API: Check https://platform.openai.com/docs