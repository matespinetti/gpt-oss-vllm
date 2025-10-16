import os
import logging
from typing import Dict, Any, Optional
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
import asyncio

logger = logging.getLogger(__name__)

class VLLMHandler:
    def __init__(self):
        """Initialize the vLLM engine with GPT-OSS-120b model."""
        self.model_path = os.environ.get(
            "MODEL_PATH", 
            "/runpod-volume/models/gpt-oss-120b"
        )
        
        # Engine configuration for GPT-OSS with MXFP4 quantization
        self.engine_args = AsyncEngineArgs(
            model=self.model_path,
            # CRITICAL: Don't override quantization - it's already MXFP4 in the model
            # The special vLLM build (0.10.1+gptoss) supports this
            tensor_parallel_size=int(os.environ.get("TENSOR_PARALLEL_SIZE", "1")),
            gpu_memory_utilization=float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.90")),
            # GPT-OSS supports up to 131072 tokens
            max_model_len=int(os.environ.get("MAX_MODEL_LEN", "32768")),
            dtype=os.environ.get("DTYPE", "bfloat16"),
            trust_remote_code=True,
            # Enable async scheduling for better throughput (recommended for GPT-OSS)
            enforce_eager=False,
            max_num_seqs=int(os.environ.get("MAX_NUM_SEQS", "512")),
            # Enable chunked prefill for better throughput
            enable_chunked_prefill=True,
        )
        
        self.engine = None
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize the async engine."""
        try:
            logger.info(f"Initializing vLLM engine with model: {self.model_path}")
            logger.info(f"Tensor parallel size: {self.engine_args.tensor_parallel_size}")
            logger.info(f"Max model length: {self.engine_args.max_model_len}")
            logger.info(f"GPU memory utilization: {self.engine_args.gpu_memory_utilization}")
            
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            logger.info("vLLM engine initialized successfully with MXFP4 quantization")
        except Exception as e:
            logger.error(f"Failed to initialize vLLM engine: {e}")
            raise
    
    async def generate(self, prompt: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate text using vLLM engine."""
        try:
            # Extract sampling parameters
            sampling_params = SamplingParams(
                temperature=params.get("temperature", 0.7),
                top_p=params.get("top_p", 0.9),
                top_k=params.get("top_k", 50),
                max_tokens=params.get("max_tokens", 512),
                presence_penalty=params.get("presence_penalty", 0.0),
                frequency_penalty=params.get("frequency_penalty", 0.0),
                repetition_penalty=params.get("repetition_penalty", 1.0),
                stop=params.get("stop", None),
                stream=params.get("stream", False),
            )
            
            # Generate request ID
            request_id = f"req_{os.urandom(8).hex()}"
            
            # Stream or non-stream generation
            if params.get("stream", False):
                return await self._generate_stream(prompt, sampling_params, request_id)
            else:
                return await self._generate_non_stream(prompt, sampling_params, request_id)
                
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            raise
    
    async def _generate_non_stream(self, prompt: str, sampling_params: SamplingParams, request_id: str) -> Dict[str, Any]:
        """Non-streaming generation."""
        # Add request to engine
        results_generator = self.engine.generate(prompt, sampling_params, request_id)
        
        # Collect all outputs
        final_output = None
        async for request_output in results_generator:
            final_output = request_output
        
        if final_output is None:
            raise RuntimeError("No output generated")
        
        # Format response
        output = final_output.outputs[0]
        return {
            "text": output.text,
            "tokens": len(output.token_ids),
            "finish_reason": output.finish_reason,
        }
    
    async def _generate_stream(self, prompt: str, sampling_params: SamplingParams, request_id: str):
        """Streaming generation."""
        results_generator = self.engine.generate(prompt, sampling_params, request_id)
        
        async for request_output in results_generator:
            output = request_output.outputs[0]
            yield {
                "text": output.text,
                "tokens": len(output.token_ids),
                "finish_reason": output.finish_reason,
                "done": request_output.finished,
            }
    
    def handle_request(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle incoming RunPod requests.
        
        Expected input format:
        {
            "input": {
                "prompt": "Your prompt here",
                "temperature": 0.7,
                "max_tokens": 512,
                ...
            }
        }
        """
        try:
            job_input = job.get("input", {})
            prompt = job_input.get("prompt")
            
            if not prompt:
                return {
                    "error": "No prompt provided in input"
                }
            
            # Extract parameters
            params = {
                "temperature": job_input.get("temperature", 0.7),
                "top_p": job_input.get("top_p", 0.9),
                "top_k": job_input.get("top_k", 50),
                "max_tokens": job_input.get("max_tokens", 512),
                "presence_penalty": job_input.get("presence_penalty", 0.0),
                "frequency_penalty": job_input.get("frequency_penalty", 0.0),
                "repetition_penalty": job_input.get("repetition_penalty", 1.0),
                "stop": job_input.get("stop"),
                "stream": job_input.get("stream", False),
            }
            
            # Run async generation in sync context
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If loop is already running, create a new task
                result = loop.create_task(self.generate(prompt, params))
                output = loop.run_until_complete(result)
            else:
                output = loop.run_until_complete(self.generate(prompt, params))
            
            return output
            
        except Exception as e:
            logger.error(f"Error handling request: {e}", exc_info=True)
            return {
                "error": str(e)
            }