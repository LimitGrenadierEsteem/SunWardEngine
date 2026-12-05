//! Bounded diagnostic history of explicit GPU location writes. Does not
//! release a wait, predict a signal, or change the execution order.
use std::{collections::VecDeque,sync::{Mutex,OnceLock},time::Instant};

#[derive(Clone,Copy,Debug)]
struct Event {
    stage: &'static str, address: usize, value: u64, bytes: usize,
    recording: usize, queue: usize, ms: u64,
}
const CAPACITY:usize=32768;
static HISTORY:OnceLock<Mutex<VecDeque<Event>>>=OnceLock::new();
pub(crate) fn enabled()->bool{
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||std::env::var_os("SCARLETT_VALUE_TRACE").is_some_and(|v|v=="1"))
}
fn push(history:&mut VecDeque<Event>,event:Event,capacity:usize){
    if history.len()==capacity{history.pop_front();}
    history.push_back(event);
}
fn related(e:&Event,address:usize,bytes:usize)->bool{
    e.address<address.saturating_add(bytes) && address<e.address.saturating_add(e.bytes)
}
pub(crate) fn record(stage:&'static str,address:usize,value:u64,bytes:usize,recording:usize,queue:usize){
    if !enabled() || address==0 || !matches!(bytes,4|8){return;}
    static START:OnceLock<Instant>=OnceLock::new();
    let ms=START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let event=Event{stage,address,value:if bytes==4{value&0xffff_ffff}else{value},bytes,recording,queue,ms};
    let mut history=HISTORY.get_or_init(||Mutex::new(VecDeque::new())).lock().unwrap_or_else(|e|e.into_inner());
    push(&mut history,event,CAPACITY);
}
pub(crate) fn report(address:usize,bytes:usize,reference:u64){
    if !enabled(){return;}
    let (events,retained,matching)={
        let history=HISTORY.get_or_init(||Mutex::new(VecDeque::new())).lock().unwrap_or_else(|e|e.into_inner());
        let mut matching=0;
        let mut events=Vec::new();
        for e in history.iter().rev().filter(|e|related(e,address,bytes)){
            matching+=1;
            if events.len()<16{events.push(*e);}
        }
        (events,history.len(),matching)
    };
    tracing::warn!(address=format_args!("{address:#x}"),bytes,reference,retained,matching,
        "PC value signal trace (bounded history; missing events are not proof of missing writes)");
    for e in events.iter().rev(){
        tracing::warn!(stage=e.stage,write_address=format_args!("{:#x}",e.address),value=e.value,
            bytes=e.bytes,recording=format_args!("{:#x}",e.recording),queue=format_args!("{:#x}",e.queue),ms=e.ms,
            "PC value signal event");
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test] fn value_signal_trace_is_bounded_and_overlap_aware(){
        let mut h=VecDeque::new();
        for address in [0x1000,0x1004,0x2000]{
            push(&mut h,Event{stage:"record",address,value:1,bytes:4,recording:1,queue:0,ms:0},2);
        }
        assert_eq!(h.len(),2);
        assert!(related(&h[0],0x1000,8));
        assert!(!related(&h[0],0x1000,4));
        assert!(!related(&h[1],0x1000,8));
    }
}
