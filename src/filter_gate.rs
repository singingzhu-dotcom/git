use std::{cell::{RefCell,Cell},sync::OnceLock};
#[derive(Clone,Copy)]pub enum Mode{Binary,Rank}
struct State{mask:Option<Vec<u8>>,mode:Mode}
thread_local!{static STATE:RefCell<State>=const{RefCell::new(State{mask:None,mode:Mode::Binary})};}
#[derive(Default,Clone,Copy,serde::Serialize)]pub struct Counts{pub checks:u64,pub accepted:u64,pub binary:u64,pub rank:u64,pub scored:u64,pub batches:u64,pub trace:u64,pub blocks:u64,pub block_trace:u64,pub prefix_checks:[u64;3],pub prefix_accept:[u64;3],pub prefix_us:[f64;3]}
#[cfg(feature="gate_profile")]thread_local!{static COUNTS:RefCell<Counts>=const{RefCell::new(Counts{checks:0,accepted:0,binary:0,rank:0,scored:0,batches:0,trace:0,blocks:0,block_trace:0,prefix_checks:[0;3],prefix_accept:[0;3],prefix_us:[0.;3]})};}
thread_local!{static EARLY:Cell<bool>=const{Cell::new(false)};static SCALAR_POST:Cell<bool>=const{Cell::new(false)};}
#[cfg(feature="gate_profile")]thread_local!{static START:RefCell<Option<std::time::Instant>>=const{RefCell::new(None)};}
pub fn early()->bool{EARLY.with(|x|x.get())}
pub fn set_scalar(v:bool){SCALAR_POST.with(|x|x.set(v));}
pub fn scalar_post()->bool{SCALAR_POST.with(|x|x.get())}
pub fn set_early(v:bool){EARLY.with(|x|x.set(v));}
#[inline]pub fn note_score(n:u64,batch:bool){#[cfg(feature="gate_profile")]COUNTS.with(|c|{let mut c=c.borrow_mut();c.scored+=n;c.batches+=batch as u64;});#[cfg(not(feature="gate_profile"))]let _=(n,batch);}
#[inline]pub fn note_block(id:usize,dot:f32,threshold:f32,len:usize){#[cfg(feature="gate_profile")]COUNTS.with(|c|{let mut c=c.borrow_mut();c.blocks+=1;c.block_trace=c.block_trace.wrapping_mul(0x100000001b3)^id as u64^((dot.to_bits()as u64)<<1)^((threshold.to_bits()as u64)<<32)^len as u64;});#[cfg(not(feature="gate_profile"))]let _=(id,dot,threshold,len);}
pub fn reset_counts(){#[cfg(feature="gate_profile")]START.with(|s|*s.borrow_mut()=Some(std::time::Instant::now()));#[cfg(feature="gate_profile")]COUNTS.with(|c|*c.borrow_mut()=Counts::default());}
pub fn counts()->Counts{#[cfg(feature="gate_profile")]{return COUNTS.with(|c|*c.borrow());}#[cfg(not(feature="gate_profile"))]{Counts::default()}}
struct StartRank{bits:Vec<u64>,prefix:Vec<u32>}
impl StartRank{#[inline]fn get(&self,start:usize)->usize{let w=start>>6;let b=start&63;self.prefix[w]as usize+(self.bits[w]&((1u64<<b)-1)).count_ones()as usize}}
static RANK:OnceLock<StartRank>=OnceLock::new();
pub fn init_rank(starts:&[usize],end:usize)->usize{assert!(starts.windows(2).all(|a|a[0]<a[1]));let mut bits=vec![0u64;(end+63)/64];for &s in starts{bits[s>>6]|=1u64<<(s&63);}let mut prefix=Vec::with_capacity(bits.len());let mut sum=0;for &w in&bits{prefix.push(sum);sum+=w.count_ones();}assert_eq!(sum as usize,starts.len());let rank=StartRank{bits,prefix};for(d,&s)in starts.iter().enumerate(){assert_eq!(rank.get(s),d);}let bytes=rank.bits.capacity()*8+rank.prefix.capacity()*4;assert!(RANK.set(rank).is_ok());bytes}
pub fn set_mode(mask:&[u8],mode:Mode){STATE.with(|s|*s.borrow_mut()=State{mask:Some(mask.to_vec()),mode});}
pub fn set(mask:&[u8]){set_mode(mask,Mode::Binary);}
pub fn clear(){STATE.with(|s|s.borrow_mut().mask=None);}
#[inline]pub fn accept<F:FnOnce()->usize>(doc:F)->bool{STATE.with(|s|s.borrow().mask.as_ref().is_none_or(|m|m[doc()]!=0))}
#[inline]pub fn accept_offset<F:FnOnce()->usize>(start:usize,doc:F)->bool{
 STATE.with(|s|{let s=s.borrow();let(yes,which)=if let Some(m)=&s.mask{match s.mode{Mode::Binary=>(m[doc()]!=0,1),Mode::Rank=>(m[RANK.get().unwrap().get(start)]!=0,2)}}else{(true,0)};
 #[cfg(feature="gate_profile")]COUNTS.with(|c|{let mut c=c.borrow_mut();c.checks+=1;c.accepted+=yes as u64;c.binary+=(which==1)as u64;c.rank+=(which==2)as u64;c.trace=c.trace.wrapping_mul(0x100000001b3)^start as u64^((yes as u64)<<63);for(i,m)in[250,500,1000].iter().enumerate(){if c.checks==*m{c.prefix_checks[i]=c.checks;c.prefix_accept[i]=c.accepted;c.prefix_us[i]=START.with(|s|s.borrow().as_ref().unwrap().elapsed().as_secs_f64()*1e6);}}});
 #[cfg(not(feature="gate_profile"))]let _=which;
 yes})
}
