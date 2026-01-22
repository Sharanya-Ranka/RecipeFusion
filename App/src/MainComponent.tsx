import React, { useState } from 'react';
import { Send, Clock, CheckCircle, Loader2, Power, StopCircle } from 'lucide-react';
import type {InferenceResponse, RequestStatus, ServerStatus, RequestItem} from "./types"


// --- CONFIGURATION ---
const API_BASE_URL = "https://your-api-gateway-id.execute-api.us-east-1.amazonaws.com/prod";
const START_URL = "https://pnt56my7eqzqwyqkyo6gzugzku0hmivi.lambda-url.us-east-1.on.aws/";
const INFER_URL = "https://ngg7vjxqm3rvuxckw4ooxy3feq0zkwyk.lambda-url.us-east-1.on.aws/";
const STOP_URL  = "https://uczyzza3yiig5pfaavgzfivsii0doytx.lambda-url.us-east-1.on.aws/";

export default function MainComponent() {
  // --- STATE ---
  const [serverStatus, setServerStatus] = useState<ServerStatus>('running');
  const [requests, setRequests] = useState<RequestItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  
  // Inputs
  const [title, setTitle] = useState<string>('');
  const [textInput, setTextInput] = useState<string>('');

  // --- 1. SERVER CONTROLS ---
  const handleServerAction = async (action: 'start' | 'stop') => {
    const newStatus = action === 'start' ? 'starting' : 'stopping';
    const finalStatus = action === 'start' ? 'running' : 'stopped';
    const SERVER_ACTION_URL = action === 'start' ? START_URL: STOP_URL;

    setServerStatus(newStatus);
    try {
      await fetch(`${SERVER_ACTION_URL}`, { method: 'POST' });
      // Simulate delay for UI feedback since these operations take time
    //   setTimeout(() => setServerStatus(finalStatus), 2000);
    } catch (e) {
      console.error(`Failed to ${action} server`, e);
      setServerStatus('stopped'); // Fallback to stopped on error
    }
  };

  // --- 2. SEND INFERENCE REQUEST (Direct Await) ---
  const handleSend = async () => {
    if (!title || !textInput) return;

    const reqId = Date.now().toString();
    
    // 1. Create Request Object
    const newRequest: RequestItem = {
      id: reqId,
      title,
      text: textInput,
      status: 'processing', // Start directly in processing
      result: null,
      timestamp: new Date().toLocaleTimeString()
    };

    // 2. Update State & Clear Inputs
    setRequests(prev => [newRequest, ...prev]); // Add new requests to top
    setSelectedId(reqId);
    setTitle('');
    setTextInput('');

    // 3. Make the API Call (The app "hangs" here waiting for response)
    try {
      const response = await fetch(`${INFER_URL}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          input_data: newRequest.text,
          request_id: reqId 
        })
      });

      const data = await response.json();

      // 4. Update success state
      setRequests(prev => prev.map(r => 
        r.id === reqId ? { ...r, status: 'completed', result: data.generated_text || JSON.stringify(data) } : r
      ));

    } catch (e) {
      // 5. Update error state
      console.error("Inference failed", e);
      setRequests(prev => prev.map(r => 
        r.id === reqId ? { ...r, status: 'error', result: 'Error: Request timed out or failed.' } : r
      ));
    }
  };

  // --- UI RENDER ---
  const selectedRequest = requests.find(r => r.id === selectedId);

  return (
    <div className="flex h-screen bg-gray-900 text-gray-100 font-sans overflow-hidden">
      
      {/* LEFT SIDEBAR */}
      <div className="w-1/3 flex flex-col border-r border-gray-700 bg-gray-800">
        
        {/* SERVER CONTROLS */}
        <div className="p-4 border-b border-gray-700 bg-black/20">
            <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-bold text-gray-400 uppercase tracking-wider">Server Status</span>
                <span className={`text-xs px-2 py-0.5 rounded font-bold uppercase ${
                    serverStatus === 'running' ? 'bg-green-900 text-green-400' : 
                    serverStatus === 'stopped' ? 'bg-red-900 text-red-400' : 'bg-yellow-900 text-yellow-400'
                }`}>
                    {serverStatus}
                </span>
            </div>
            <div className="flex gap-2">
                <button 
                    onClick={() => handleServerAction('start')}
                    disabled={serverStatus !== 'stopped'}
                    className="flex-1 bg-green-700 hover:bg-green-600 disabled:opacity-30 disabled:cursor-not-allowed py-2 rounded text-xs font-bold flex items-center justify-center gap-2"
                >
                    <Power size={14} /> START
                </button>
                <button 
                    onClick={() => handleServerAction('stop')}
                    disabled={serverStatus === 'stopped'}
                    className="flex-1 bg-red-700 hover:bg-red-600 disabled:opacity-30 disabled:cursor-not-allowed py-2 rounded text-xs font-bold flex items-center justify-center gap-2"
                >
                    <StopCircle size={14} /> STOP
                </button>
            </div>
        </div>

        {/* INPUT FORM */}
        <div className="p-4 border-b border-gray-700 flex flex-col gap-3">
          <input 
            className="bg-gray-700 border border-gray-600 rounded p-2 text-sm focus:border-blue-500 outline-none placeholder-gray-500"
            placeholder="Request Title"
            value={title} onChange={(e) => setTitle(e.target.value)}
          />
          <textarea 
            className="bg-gray-700 border border-gray-600 rounded p-2 text-sm h-20 resize-none focus:border-blue-500 outline-none placeholder-gray-500"
            placeholder="Prompt..."
            value={textInput} onChange={(e) => setTextInput(e.target.value)}
          />
          <button 
            onClick={handleSend}
            disabled={!title || !textInput}
            className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-white py-2 rounded text-sm font-medium flex items-center justify-center gap-2 transition-colors"
          >
            <Send size={16} /> Generate Response
          </button>
        </div>

        {/* LIST */}
        <div className="flex-1 overflow-y-auto p-2 space-y-2">
          {requests.length === 0 && (
            <div className="text-center text-gray-500 mt-10 text-xs">No requests yet.</div>
          )}
          {requests.map(req => (
            <div 
              key={req.id} onClick={() => setSelectedId(req.id)}
              className={`p-3 rounded cursor-pointer border transition-colors ${selectedId === req.id ? 'bg-blue-900/30 border-blue-500/50' : 'bg-gray-700/50 border-gray-700 hover:bg-gray-700'}`}
            >
              <div className="flex justify-between items-center">
                <span className="font-semibold text-sm truncate w-32">{req.title}</span>
                <StatusIcon status={req.status} />
              </div>
              <div className="text-[10px] text-gray-400 mt-1 flex justify-between">
                <span>ID: {req.id.slice(-4)}</span>
                <span>{req.timestamp}</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* RIGHT OUTPUT */}
      <div className="flex-1 bg-gray-900 p-8 flex flex-col">
        {selectedRequest ? (
            <div className="max-w-3xl w-full mx-auto h-full flex flex-col">
                <h2 className="text-2xl font-bold text-white mb-6 border-b border-gray-800 pb-4">{selectedRequest.title}</h2>
                <div className="bg-black/40 p-6 rounded-xl border border-gray-800 flex-1 shadow-lg overflow-auto">
                    <h3 className="text-xs font-bold text-blue-400 uppercase mb-4">Response</h3>
                    
                    {selectedRequest.status === 'completed' ? (
                        <p className="text-gray-200 whitespace-pre-wrap font-mono text-sm leading-relaxed">{selectedRequest.result}</p>
                    ) : selectedRequest.status === 'error' ? (
                        <p className="text-red-400 whitespace-pre-wrap font-mono text-sm">{selectedRequest.result}</p>
                    ) : (
                        <div className="flex flex-col items-center justify-center h-full text-gray-500 gap-4">
                            <Loader2 className="animate-spin text-blue-500" size={48} />
                            <div className="text-center">
                              <p className="text-lg font-medium text-gray-300">Generating...</p>
                              <p className="text-xs text-gray-500 mt-2">Waiting for response from SageMaker</p>
                            </div>
                        </div>
                    )}
                </div>
            </div>
        ) : (
            <div className="h-full flex flex-col items-center justify-center text-gray-600">
               <div className="p-4 bg-gray-800/50 rounded-full mb-4">
                  <Send size={32} className="opacity-50" />
               </div>
               <p>Select a request to view details</p>
            </div>
        )}
      </div>
    </div>
  );
}

// --- HELPER ---
function StatusIcon({ status }: { status: RequestStatus }) {
  switch (status) {
    case 'completed': return <CheckCircle size={16} className="text-green-500" />;
    case 'processing': return <Loader2 size={16} className="text-blue-400 animate-spin" />;
    case 'error': return <div className="text-red-500 font-bold px-1">!</div>;
    default: return <Clock size={16} className="text-gray-500" />;
  }
}