import React from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import './styles/theme.css'
import './style.css'
import './styles/pages.css'
import './styles/specimen3d.css'
import './styles/poster.css'
import './styles/shell.css'

createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>)
