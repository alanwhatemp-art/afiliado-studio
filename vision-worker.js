import {
  Florence2ForConditionalGeneration,
  AutoProcessor,
  AutoTokenizer,
  RawImage,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

const MODEL_ID = "onnx-community/Florence-2-base-ft";
let model = null, processor = null, tokenizer = null, device = "wasm";
let loading = null;

async function detectDevice() {
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) return "webgpu";
    }
  } catch {}
  return "wasm";
}
async function loadModel() {
  if (model) return;
  if (loading) return loading;
  loading = (async () => {
    device = await detectDevice();
    const progress_callback = info => {
      if (info && info.status === "progress") {
        self.postMessage({type:"progress",file:info.file||"",progress:info.progress||0});
      }
    };
    processor = await AutoProcessor.from_pretrained(MODEL_ID,{progress_callback});
    tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID,{progress_callback});
    model = await Florence2ForConditionalGeneration.from_pretrained(MODEL_ID,{
      dtype:{
        embed_tokens:"q4",
        vision_encoder:"q4",
        encoder_model:"q4",
        decoder_model_merged:"q4"
      },
      device,
      progress_callback
    });
  })();
  try { await loading; }
  catch(e) { loading=null; throw e; }
}
self.onmessage = async event => {
  const data=event.data||{};
  try {
    if(data.type==="load"){
      self.postMessage({type:"loading"});
      await loadModel();
      self.postMessage({type:"ready",device});
    }
    if(data.type==="caption"){
      await loadModel();
      self.postMessage({type:"working",device});
      const image=await RawImage.fromURL(data.image);
      const inputs=await processor(image);
      const task="<MORE_DETAILED_CAPTION>";
      const prompts=processor.construct_prompts(task);
      const textInputs=tokenizer(prompts);
      const ids=await model.generate({
        ...textInputs,
        ...inputs,
        max_new_tokens:180,
        num_beams:1,
        do_sample:false
      });
      const decoded=tokenizer.batch_decode(ids,{skip_special_tokens:false})[0];
      const result=processor.post_process_generation(decoded,task,image.size);
      const caption=typeof result==="string"?result.trim():String(result?.[task]||"").trim();
      self.postMessage({type:"caption",caption,device});
    }
  } catch(error) {
    self.postMessage({type:"error",message:error?.message||String(error)});
  }
};