// Per-session state external to the captured single-stream draft graph.
// The fitted long-term profile and the immutable vocabulary index remain shared.
namespace vi {
struct Bank {
 Feedback feedback;
 float freq[F],mass[G];
 int ids[F], used,age,count,kept,errors,drafted;
 bool first;
};
static Bank* banks;
static Feedback *lane_host,*lane_gpu,snapshot[8];
static void *lane_scratch;
static constexpr int lane_parts=(W+4)*4;
static constexpr size_t lane_bytes=lane_parts*(sizeof(float2)+8*sizeof(float));
static int current,capacity;
static State* extra;
static Window *primary,*mapped,*cpu;
static void exchange(Bank& b,bool save) {
 auto swap_data=[&](auto& live,auto& slot){
  if(save)memcpy(&slot,&live,sizeof(live));else memcpy(&live,&slot,sizeof(live));
 };
 swap_data(*host,b.feedback);swap_data(freq,b.freq);swap_data(groupmass,b.mass);
 swap_data(freq_ids,b.ids);swap_data(used_,b.used);swap_data(age_,b.age);
 swap_data(count_,b.count);swap_data(kept_,b.kept);swap_data(errors_,b.errors);
 swap_data(drafted_count,b.drafted);swap_data(first_chain,b.first);
}
static void activate(int id){
 if(!banks || current==id)return;
 if(unsigned(id)>=unsigned(capacity))throw std::runtime_error("invalid RIT slot");
 exchange(banks[current],true);
 current=id;
 exchange(banks[id],false);
 slot_state=id?extra+id-1:state;
 slot_window=id?mapped+id-1:window_gpu;
 window_host=id?cpu+id-1:primary;
}
static void start_slots(int slots){
 if(!state||slots<=1)return;
 capacity=slots;current=0;primary=window_host;
 banks=new Bank[slots]();
 check(cudaHostAlloc(&lane_host,8*sizeof(Feedback),cudaHostAllocMapped));
 check(cudaHostGetDevicePointer(&lane_gpu,lane_host,0));
 check(cudaMalloc(&lane_scratch,8*lane_bytes));
 check(cudaMalloc(&extra,(slots-1)*sizeof(State)));
 check(cudaHostAlloc(&cpu,(slots-1)*sizeof(Window),cudaHostAllocMapped));
 check(cudaHostGetDevicePointer(&mapped,cpu,0));
 memset(cpu,0,(slots-1)*sizeof(Window));
 for(int i=1;i<slots;i++){activate(i);reset();first_chain=true;}
 activate(0);
 fprintf(stderr,"RiT per-slot histories %d, shared calibrated index\n",slots);
}
static void stop_slots(){
 if(!banks)return;
 activate(0);check(cudaFree(extra));check(cudaFreeHost(cpu));
 check(cudaFreeHost(lane_host));check(cudaFree(lane_scratch));lane_host=lane_gpu=nullptr;lane_scratch=nullptr;
 delete[] banks;banks=nullptr;
}
}
