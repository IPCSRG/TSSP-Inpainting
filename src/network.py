
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models 
from torch.nn.utils.spectral_norm import spectral_norm
# from spatial_correlation_sampler import spatial_correlation_sample 
from src.resample2d import Resample2d
import torchvision.utils as vutils
from UT.tools import extract_image_patches, flow_to_image, \
    reduce_mean, reduce_sum, default_loader, same_padding



class Discriminator(nn.Module):
    def __init__(self, input_dim=3, dim=64, n_layers=3, 
                norm='none', activ='lrelu', pad_type='reflect', use_sn=True):
        super(Discriminator, self).__init__()
        
        self.model = nn.ModuleList()
        self.model.append(Conv2dBlock(input_dim,dim,4,2,1,'none',activ,pad_type,use_sn=use_sn))
        dim_in = dim
        for i in range(n_layers - 1):
            dim_out = min(dim*8, dim_in*2)
            self.model.append(DownsampleResBlock(dim_in,dim_out,'none',activ,pad_type,use_sn))
            dim_in = dim_out

        self.model.append(Conv2dBlock(dim_in,1,1,1,activation='none',use_bias=False, use_sn=use_sn))
        self.model = nn.Sequential(*self.model)

    def forward(self, x):
        return self.model(x)

class MultiDiscriminator(nn.Module):
    def __init__(self, **parameter_dic):
        super(MultiDiscriminator, self).__init__()
        self.model_1 = Discriminator(**parameter_dic)
        self.down = nn.AvgPool2d(3, stride=2, padding=[1, 1], count_include_pad=False)
        self.model_2 = Discriminator(**parameter_dic)
        
    def forward(self, x):
        pre1 = self.model_1(x)
        pre2 = self.model_2(self.down(x))
        return [pre1, pre2]        

class StructureGen(nn.Module):
    def __init__(self, input_dim=3, dim=64, n_res=4, activ='relu',
                 norm='in', pad_type='reflect', use_sn=True, use_cuda=True, device_ids=None):
        super(StructureGen, self).__init__()
        self.use_cuda = use_cuda
        self.device_ids = device_ids
        self.down_sample=nn.ModuleList()
        self.up_sample=nn.ModuleList()
        self.content_param=nn.ModuleList()

        self.input_layer = Conv2dBlock(input_dim*2+1+3, dim, 7, 1, 3, norm, activ, pad_type, use_sn=use_sn)
        self.down_sample += [nn.Sequential(
            Conv2dBlock(dim, 2*dim, 4, 2, 1, norm, activ, pad_type, use_sn=use_sn),
            Conv2dBlock(2*dim, 2*dim, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn))]

        self.down_sample += [nn.Sequential(
            Conv2dBlock(2*dim, 4*dim, 4, 2, 1,norm, activ, pad_type, use_sn=use_sn),
            Conv2dBlock(4*dim, 4*dim, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn))]

        self.down_sample += [nn.Sequential(
            Conv2dBlock(4*dim, 8*dim, 4, 2, 1,norm, activ, pad_type, use_sn=use_sn))]
        dim = 8*dim
        # content decoder
        self.up_sample += [(nn.Sequential(
            ResBlocks(n_res, dim, norm, activ, pad_type=pad_type),
            nn.Upsample(scale_factor=2),
            Conv2dBlock(dim, dim // 2, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn)) )]

        #
        self.up_sample += [(nn.Sequential(ResBlocks(n_res, dim // 2, norm, activ, pad_type=pad_type)))]
        self.up_sample += [(nn.Sequential(nn.Upsample(scale_factor=2),
                                          Conv2dBlock(dim // 2, dim // 4, 5, 1, 2, norm, activ, pad_type,
                                                      use_sn=use_sn)))]

        self.up_sample += [(nn.Sequential(
            ResBlocks(n_res, dim//4, norm, activ, pad_type=pad_type),
            nn.Upsample(scale_factor=2),
            Conv2dBlock(dim//4, dim//8, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn)) )]

        self.content_param += [Conv2dBlock(dim//2, dim//2, 5, 1, 2, norm, activ, pad_type)]
        self.content_param += [Conv2dBlock(dim//4, dim//4, 5, 1, 2, norm, activ, pad_type)]
        self.content_param += [Conv2dBlock(dim//8, dim//8, 5, 1, 2, norm, activ, pad_type)]

        self.image_net = Get_image(dim//8, input_dim)



    def forward(self, inputs, mask):
        x0 = self.input_layer(inputs)
        x1 = self.down_sample[0](x0)
        x2 = self.down_sample[1](x1)
        x3 = self.down_sample[2](x2)
        u1 = self.up_sample[0](x3) + self.content_param[0](x2)
        u2 = self.up_sample[1](u1)
        u4 = self.up_sample[2](u2) + self.content_param[1](x1)
        u5 = self.up_sample[3](u4) + self.content_param[2](x0)
        images_out = self.image_net(u5)
        return images_out


class FlowGen(nn.Module):
    def __init__(self, input_dim=3, dim=64, n_res=2, activ='relu',
                norm_flow='ln', norm_conv='in', pad_type='reflect', use_sn=True):
        super(FlowGen, self).__init__()
                 

        self.conv_column = ConvColumn(input_dim, dim, n_res, activ, norm_conv, pad_type, use_sn)

    def forward(self, inputs):

        images_out = self.conv_column(inputs)
        return images_out



class ConvColumn(nn.Module):
    def __init__(self, input_dim=3, dim=64, n_res=2, activ='lrelu',
                 norm='ln', pad_type='reflect', use_sn=True):
        super(ConvColumn, self).__init__()

        self.down_sample  = nn.ModuleList()
        self.up_sample    = nn.ModuleList()


        self.down_sample += [nn.Sequential(
                            Conv2dBlock(input_dim*2+1, dim//2, 7, 1, 3, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim//2, dim,   4, 2, 1, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim,    dim,   5, 1, 2, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim,    2*dim, 4, 2, 1, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(2*dim,  2*dim, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn))]

        self.down_sample += [nn.Sequential(
                            Conv2dBlock(2*dim,  4*dim, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(4*dim,  8*dim, 4, 2, 1, norm, activ, pad_type, use_sn=use_sn))]
        dim = 8*dim

        # content decoder
        self.up_sample   += [(nn.Sequential(
                             ResBlocks(n_res, dim, norm, activ, pad_type=pad_type),
                             nn.Upsample(scale_factor=2),
                             Conv2dBlock(dim, dim//2, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn)) )]

        self.up_sample   += [(nn.Sequential(
                            Conv2dBlock(dim//2, dim//2, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),
                            ResBlocks(n_res, dim//2, norm, activ, pad_type=pad_type),
                            nn.Upsample(scale_factor=2),
                            Conv2dBlock(dim//2, dim//4, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),

                            ResBlocks(n_res, dim//4, norm, activ, pad_type=pad_type),
                            nn.Upsample(scale_factor=2),
                            Conv2dBlock(dim//4, dim//8, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),
                            Get_image(dim//8, input_dim)) )]         

    def forward(self, inputs):
        x1 = self.down_sample[0](inputs)
        x2 = self.down_sample[1](x1)
        u1 = self.up_sample[0](x2)
        images_out = self.up_sample[1](u1)
        return images_out

class SMNetwork(nn.Module):
    def __init__(self, input_dim=3, dim=64, n_res=2, activ='lrelu',
                 norm='ln', pad_type='reflect', use_sn=True):
        super(SMNetwork, self).__init__()

        self.down_sample  = nn.ModuleList()
        self.up_sample    = nn.ModuleList()


        self.down_sample += [nn.Sequential(
                            Conv2dBlock(input_dim*2+1, dim//2, 7, 1, 3, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim//2, dim,   4, 2, 1, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim,    dim,   5, 1, 2, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(dim,    2*dim, 4, 2, 1, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(2*dim,  2*dim, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn))]

        self.down_sample += [nn.Sequential(
                            Conv2dBlock(2*dim,  4*dim, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn),
                            Conv2dBlock(4*dim,  8*dim, 4, 2, 1, norm, activ, pad_type, use_sn=use_sn))]
        dim = 8*dim

        # content decoder
        self.up_sample   += [(nn.Sequential(
                             ResBlocks(n_res, dim, norm, activ, pad_type=pad_type),
                             nn.Upsample(scale_factor=2),
                             Conv2dBlock(dim, dim//2, 5, 1, 2, norm, activ, pad_type, use_sn=use_sn)) )]

        self.up_sample   += [(nn.Sequential(
                            Conv2dBlock(dim//2, dim//2, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),
                            ResBlocks(n_res, dim//2, norm, activ, pad_type=pad_type),
                            nn.Upsample(scale_factor=2),
                            Conv2dBlock(dim//2, dim//4, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),

                            ResBlocks(n_res, dim//4, norm, activ, pad_type=pad_type),
                            nn.Upsample(scale_factor=2),
                            Conv2dBlock(dim//4, dim//8, 5, 1, 2,norm, activ, pad_type, use_sn=use_sn),
                            Get_image(dim//8, input_dim)) )]

    def forward(self, inputs):
        x1 = self.down_sample[0](inputs)
        x2 = self.down_sample[1](x1)
        u1 = self.up_sample[0](x2)
        images_out = self.up_sample[1](u1)
        return images_out

# Basic Blocks
class Get_image(nn.Module):
    def __init__(self, input_dim, output_dim, activation='tanh'):
        super(Get_image, self).__init__()
        self.conv = Conv2dBlock(input_dim, output_dim, kernel_size=3, stride=1,
                     padding=1, pad_type='reflect', activation=activation)
    def forward(self, x):
        return self.conv(x) 

class ResBlocks(nn.Module):
    def __init__(self, num_blocks, dim, norm='in', activation='relu', pad_type='zero', use_sn=False):
        super(ResBlocks, self).__init__()
        self.model = []
        for i in range(num_blocks):
            self.model += [ResBlock(dim, norm=norm, activation=activation, pad_type=pad_type, use_sn=use_sn)]
        self.model = nn.Sequential(*self.model)

    def forward(self, x):
        return self.model(x)

class ResBlock(nn.Module):
    def __init__(self, dim, norm='in', activation='relu', pad_type='zero', use_sn=False):
        super(ResBlock, self).__init__()

        model = []
        model += [Conv2dBlock(dim ,dim, 3, 1, 2, norm=norm, activation=activation, pad_type=pad_type, use_sn=use_sn,dilation=2)]
        model += [Conv2dBlock(dim ,dim, 3, 1, 1, norm=norm, activation='none', pad_type=pad_type, use_sn=use_sn)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        residual = x
        out = self.model(x)
        out += residual
        return out

class DilationBlock(nn.Module):
    def __init__(self, dim, norm='in', activation='relu', pad_type='zero'):
        super(DilationBlock, self).__init__()

        model = []
        model += [Conv2dBlock(dim ,dim, 3, 1, 2, norm=norm, activation=activation, pad_type=pad_type, dilation=2)]
        model += [Conv2dBlock(dim ,dim, 3, 1, 4, norm=norm, activation=activation, pad_type=pad_type, dilation=4)]
        model += [Conv2dBlock(dim ,dim, 3, 1, 8, norm=norm, activation=activation, pad_type=pad_type, dilation=8)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        out = self.model(x)
        return out 

class Conv2dBlock(nn.Module):
    def __init__(self, input_dim ,output_dim, kernel_size, stride,
                 padding=0, norm='none', activation='relu', pad_type='zero', dilation=1, 
                 use_bias=True, use_sn=False):
        super(Conv2dBlock, self).__init__()
        self.use_bias = use_bias
        # initialize padding
        if pad_type == 'reflect':
            self.pad = nn.ReflectionPad2d(padding)
        elif pad_type == 'replicate':
            self.pad = nn.ReplicationPad2d(padding)
        elif pad_type == 'zero':
            self.pad = nn.ZeroPad2d(padding)
        else:
            assert 0, "Unsupported padding type: {}".format(pad_type)

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm2d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm2d(norm_dim)
        elif norm == 'ln':
            self.norm = LayerNorm(norm_dim)
        elif norm == 'adain':
            self.norm = AdaptiveInstanceNorm2d(norm_dim)
        elif norm == 'none':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'none':
            self.activation = None
        else:
            assert 0, "Unsupported activation: {}".format(activation)

        # initialize convolution
        if use_sn:
            self.conv = spectral_norm(nn.Conv2d(input_dim, output_dim, kernel_size, stride, bias=self.use_bias, dilation=dilation))
        else:
            self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride, bias=self.use_bias, dilation=dilation)

    def forward(self, x):
        x = self.conv(self.pad(x))
        if self.norm:
            x = self.norm(x)           
        if self.activation:
            x = self.activation(x)
        return x

class TransConv2dBlock(nn.Module):
    def __init__(self, input_dim ,output_dim, kernel_size, stride,
                 padding=0, norm='none', activation='relu'):
        super(TransConv2dBlock, self).__init__()
        self.use_bias = True

        # initialize normalization
        norm_dim = output_dim
        if norm == 'bn':
            self.norm = nn.BatchNorm2d(norm_dim)
        elif norm == 'in':
            self.norm = nn.InstanceNorm2d(norm_dim)
        elif norm == 'in_affine':
            self.norm = nn.InstanceNorm2d(norm_dim, affine=True)                
        elif norm == 'ln':
            self.norm = LayerNorm(norm_dim)
        elif norm == 'adain':
            self.norm = AdaptiveInstanceNorm2d(norm_dim)
        elif norm == 'none':
            self.norm = None
        else:
            assert 0, "Unsupported normalization: {}".format(norm)

        # initialize activation
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'lrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'prelu':
            self.activation = nn.PReLU()
        elif activation == 'selu':
            self.activation = nn.SELU(inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'none':
            self.activation = None
        else:
            assert 0, "Unsupported activation: {}".format(activation)

        # initialize convolution
        self.transConv = nn.ConvTranspose2d(input_dim, output_dim, kernel_size, stride, padding, bias=self.use_bias)

    def forward(self, x):
        x = self.transConv(x)
        if self.norm:
            x = self.norm(x)
        if self.activation:
            x = self.activation(x)
        return x

class AdaptiveInstanceNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(AdaptiveInstanceNorm2d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        # weight and bias are dynamically assigned
        self.weight = None
        self.bias = None
        # just dummy buffers, not used
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        assert self.weight is not None and self.bias is not None, "Please assign weight and bias before calling AdaIN!"
        b, c = x.size(0), x.size(1)
        running_mean = self.running_mean.repeat(b)
        running_var = self.running_var.repeat(b)

        # Apply instance norm
        x_reshaped = x.contiguous().view(1, b * c, *x.size()[2:])

        out = F.batch_norm(
            x_reshaped, running_mean, running_var, self.weight, self.bias,
            True, self.momentum, self.eps)

        return out.view(b, c, *x.size()[2:])

    def __repr__(self):
        return self.__class__.__name__ + '(' + str(self.num_features) + ')'  

class LayerNorm(nn.Module):
    def __init__(self, n_out, eps=1e-5, affine=True):
        super(LayerNorm, self).__init__()
        self.n_out = n_out
        self.affine = affine

        if self.affine:
          self.weight = nn.Parameter(torch.ones(n_out, 1, 1))
          self.bias = nn.Parameter(torch.zeros(n_out, 1, 1))

    def forward(self, x):
        normalized_shape = x.size()[1:]
        if self.affine:
          return F.layer_norm(x, normalized_shape, self.weight.expand(normalized_shape), self.bias.expand(normalized_shape))
        else:
          return F.layer_norm(x, normalized_shape)        

class DownsampleResBlock(nn.Module):
    def __init__(self, input_dim, output_dim, norm='in', activation='relu', pad_type='zero', use_sn=False):
        super(DownsampleResBlock, self).__init__()
        self.conv_1 = nn.ModuleList()
        self.conv_2 = nn.ModuleList()

        self.conv_1.append(Conv2dBlock(input_dim,input_dim,3,1,1,'none',activation,pad_type,use_sn=use_sn))
        self.conv_1.append(Conv2dBlock(input_dim,output_dim,3,1,1,'none',activation,pad_type,use_sn=use_sn))
        self.conv_1.append(nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_1 = nn.Sequential(*self.conv_1)


        self.conv_2.append(nn.AvgPool2d(kernel_size=2, stride=2))
        self.conv_2.append(Conv2dBlock(input_dim,output_dim,1,1,0,'none',activation,pad_type,use_sn=use_sn))
        self.conv_2 = nn.Sequential(*self.conv_2)


    def forward(self, x):
        out = self.conv_1(x) + self.conv_2(x)
        return out

# class ContextualAttention(nn.Module):
#     def __init__(self, ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10,
#                  fuse=True, use_cuda=False, device_ids=None):
#         super(ContextualAttention, self).__init__()
#         self.ksize = ksize
#         self.stride = stride
#         self.rate = rate
#         self.fuse_k = fuse_k
#         self.softmax_scale = softmax_scale
#         self.fuse = fuse
#         self.use_cuda = use_cuda
#         self.device_ids = device_ids
#
#     def forward(self, f, b, mask=None):
#         """ Contextual attention layer implementation.
#         Contextual attention is first introduced in publication:
#             Generative Image Inpainting with Contextual Attention, Yu et al.
#         Args:
#             f: Input feature to match (foreground).
#             b: Input feature for match (background).
#             mask: Input mask for b, indicating patches not available.
#             ksize: Kernel size for contextual attention.
#             stride: Stride for extracting patches from b.
#             rate: Dilation for matching.
#             softmax_scale: Scaled softmax for attention.
#         Returns:
#             torch.tensor: output
#         """
#         # get shapes
#         # print('mask.shape=',mask.shape)
#         # print('f.shape=', f.shape)
#         raw_int_fs = list(f.size())   # b*c*h*w 【6,256,64,64,】
#         raw_int_bs = list(b.size())   # b*c*h*w  【6,256,64,64,】
#
#         # extract patches from background with stride and rate
#         kernel = 2 * self.rate    #kernel=4
#         # raw_w is extracted for reconstruction
#         raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
#                                       strides=[self.rate*self.stride,
#                                                self.rate*self.stride],
#                                       rates=[1, 1],
#                                       padding='same') # [N, C*k*k, L]   # [6, 4096, 1024]  L为 patch的数量
#         # raw_shape: [N, C, k, k, L]
#         raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1) #([6,256,4,4,1024])
#         raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k] #([6,1024,256,4,4])
#         raw_w_groups = torch.split(raw_w, 1, dim=0)  #分成6个([1,1024,256,4,4])
#
#         # downscaling foreground option: downscaling both foreground and
#         # background for matching and use original background for reconstruction.
#         f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
#         b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
#         int_fs = list(f.size())     # b*c*h*w  #[6,256,32,32]
#         int_bs = list(b.size())      #[6,256,32,32]
#         f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension    #6个([1,256,32,32])
#         # w shape: [N, C*k*k, L]
#         w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
#                                   strides=[self.stride, self.stride],
#                                   rates=[1, 1],
#                                   padding='same')  #([6,2304,1024])
#         # w shape: [N, C, k, k, L]
#         w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1) #([6,256,3,3,1024])
#         w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]  #([6,1024,256,3,3])
#         w_groups = torch.split(w, 1, dim=0)   #6个([1,1024,256,3,3])
#
#         # process mask
#         if mask is None:
#             mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]])
#             if self.use_cuda:
#                 mask = mask.cuda()
#         else:
#             mask = F.interpolate(mask, scale_factor=1./8., mode='nearest')  #([1,1,8,8])
#         int_ms = list(mask.size()) #[1,1,8,8]
#         # m shape: [N, C*k*k, L]
#         m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
#                                   strides=[self.stride, self.stride],
#                                   rates=[1, 1],
#                                   padding='same')  #([1,9,64])
#         # m shape: [N, C, k, k, L]
#         m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)  #([1,1,3,3,64])
#         m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k] #([1,64,1,3,3])
#         m = m[0]    # m shape: [L, C, k, k] #([64,1,3,3])
#         # mm shape: [L, 1, 1, 1]
#         mm = (reduce_mean(m, axis=[1, 2, 3], keepdim=True)==0.).to(torch.float32) #([64,1,1,1])
#         mm = mm.permute(1, 0, 2, 3) # mm shape: [1, L, 1, 1] #([1,64,1,1])
#
#         y = []
#         offsets = []
#         k = self.fuse_k   #k=3
#         scale = self.softmax_scale    # to fit the PyTorch tensor image value range   #scale=10
#         fuse_weight = torch.eye(k).view(1, 1, k, k)  # 1*1*k*k   #(1,1,3,3)
#         if self.use_cuda:
#             fuse_weight = fuse_weight.cuda()
#
#         for xi, wi, raw_wi in zip(f_groups, w_groups, raw_w_groups):
#             '''
#             xi=([1,256,32,32])
#             wi=([1,1024,256,3,3])
#             raw_wi=([1,1024,256,4,4])
#             O => output channel as a conv filter
#             I => input channel as a conv filter
#             xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
#             wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
#             raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
#             '''
#             # conv for compare
#             escape_NaN = torch.FloatTensor([1e-4])   #创建一个张量
#             if self.use_cuda:
#                 escape_NaN = escape_NaN.cuda()
#             wi = wi[0]  # [L, C, k, k]  #wi=([1024,256,3,3])
#             max_wi = torch.sqrt(reduce_sum(torch.pow(wi, 2) + escape_NaN, axis=[1, 2, 3], keepdim=True))  #([1024,1,1,1])
#             wi_normed = wi / max_wi  #([1024,256,3,3])
#             # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
#             xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  #([1,1,1024,1024]) # xi: 1*c*H*W
#             yi = F.conv2d(xi, wi_normed, stride=1)   #([1,1,1024,1024]) # [1, L, H, W]
#             # conv implementation for fuse scores to encourage large patches
#             if self.fuse:
#                 # make all of depth to spatial resolution
#                 yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  #([1,1,1024,1024])# (B=1, I=1, H=32*32, W=32*32)
#                 yi = same_padding(yi, [k, k], [1, 1], [1, 1]) #([1,1,1026,1026])
#                 yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)  #([1,1,1024,1024])
#                 yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])   #([1,32,32,32,32])# (B=1, 32, 32, 32, 32)
#                 yi = yi.permute(0, 2, 1, 4, 3)  #([1,32,32,32,32])
#                 yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3]) #([1,1,1024,1024])
#                 yi = same_padding(yi, [k, k], [1, 1], [1, 1])  #([1,1,1026,1026])
#                 yi = F.conv2d(yi, fuse_weight, stride=1)  #([1,1,1024,1024])
#                 yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])   #([1,32,32,32,32])
#                 yi = yi.permute(0, 2, 1, 4, 3).contiguous()  #([1,32,32,32,32])
#             yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)  #([1,1024,32,32])
#             # softmax to match
#             # print('yi.shape=',yi.shape)
#             # print('mm.shape=', mm.shape)
#             yi = yi * mm
#             yi = F.softmax(yi*scale, dim=1)
#             yi = yi * mm  # [1, L, H, W]
#
#             offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W
#
#             if int_bs != int_fs:
#                 # Normalize the offset value to match foreground dimension
#                 times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
#                 offset = ((offset + 1).float() * times - 1).to(torch.int64)
#             offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W
#
#             # deconv for patch pasting
#             wi_center = raw_wi[0]
#             # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
#             yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
#             y.append(yi)
#             offsets.append(offset)
#
#         y = torch.cat(y, dim=0)  # back to the mini-batch
#         y.contiguous().view(raw_int_fs)
#
#         offsets = torch.cat(offsets, dim=0)
#         offsets = offsets.view(int_fs[0], 2, *int_fs[2:])
#
#         # case1: visualize optical flow: minus current position
#         h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
#         w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
#         ref_coordinate = torch.cat([h_add, w_add], dim=1)
#         if self.use_cuda:
#             ref_coordinate = ref_coordinate.cuda()
#
#         offsets = offsets - ref_coordinate
#         # flow = pt_flow_to_image(offsets)
#
#         flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
#         flow = flow.permute(0, 3, 1, 2)
#         if self.use_cuda:
#             flow = flow.cuda()
#         # case2: visualize which pixels are attended
#         # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))
#
#         if self.rate != 1:
#             flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest')
#         # print('y.shape=',y.shape)
#         # print('flow.shape=', flow.shape)
#
#         return y, flow



class ContextualAttention128(nn.Module):
    def __init__(self, ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10,
                 fuse=True, use_cuda=False, device_ids=None):
        super(ContextualAttention128, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.rate = rate
        self.fuse_k = fuse_k
        self.softmax_scale = softmax_scale
        self.fuse = fuse
        self.use_cuda = use_cuda
        self.device_ids = device_ids


    def forward(self, f, b, mask=None):
        """ Contextual attention layer implementation.
        Contextual attention is first introduced in publication:
            Generative Image Inpainting with Contextual Attention, Yu et al.
        Args:
            f: Input feature to match (foreground).
            b: Input feature for match (background).
            mask: Input mask for b, indicating patches not available.
            ksize: Kernel size for contextual attention.
            stride: Stride for extracting patches from b.
            rate: Dilation for matching.
            softmax_scale: Scaled softmax for attention.
        Returns:
            torch.tensor: output
        """
        # get shapes
        # print('mask.shape=',mask.shape)
        # print('f.shape=', f.shape)
        raw_int_fs = list(f.size())   # b*c*h*w 【6,256,64,64,】
        raw_int_bs = list(b.size())   # b*c*h*w  【6,256,64,64,】

        # extract patches from background with stride and rate
        kernel = 2 * self.rate    #kernel=4
        # raw_w is extracted for reconstruction
        raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
                                      strides=[self.rate*self.stride,
                                               self.rate*self.stride],
                                      rates=[1, 1],
                                      padding='same') # [N, C*k*k, L]   # [6, 4096, 1024]  L为 patch的数量
        # raw_shape: [N, C, k, k, L]
        raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1) #([6,256,4,4,1024])
        raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k] #([6,1024,256,4,4])
        raw_w_groups = torch.split(raw_w, 1, dim=0)  #分成6个([1,1024,256,4,4])

        # downscaling foreground option: downscaling both foreground and
        # background for matching and use original background for reconstruction.
        f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        int_fs = list(f.size())     # b*c*h*w  #[6,256,32,32]
        int_bs = list(b.size())      #[6,256,32,32]
        f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension    #6个([1,256,32,32])
        # w shape: [N, C*k*k, L]
        w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([6,2304,1024])
        # w shape: [N, C, k, k, L]
        w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1) #([6,256,3,3,1024])
        w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]  #([6,1024,256,3,3])
        w_groups = torch.split(w, 1, dim=0)   #6个([1,1024,256,3,3])

        # process mask
        if mask is None:
            mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]])
            if self.use_cuda:
                mask = mask.cuda()
        else:

            mask = F.interpolate(mask, scale_factor=1./4., mode='nearest')  #([1,1,8,8])

        int_ms = list(mask.size()) #[1,1,8,8]
        # m shape: [N, C*k*k, L]
        m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([1,9,64])
        # m shape: [N, C, k, k, L]
        m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)  #([1,1,3,3,64])
        m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k] #([1,64,1,3,3])
        m = m[0]    # m shape: [L, C, k, k] #([64,1,3,3])
        # mm shape: [L, 1, 1, 1]
        mm = (reduce_mean(m, axis=[1, 2, 3], keepdim=True)==0.).to(torch.float32) #([64,1,1,1])
        mm = mm.permute(1, 0, 2, 3) # mm shape: [1, L, 1, 1] #([1,64,1,1])

        y = []
        offsets = []
        k = self.fuse_k   #k=3
        scale = self.softmax_scale    # to fit the PyTorch tensor image value range   #scale=10
        fuse_weight = torch.eye(k).view(1, 1, k, k)  # 1*1*k*k   #(1,1,3,3)
        if self.use_cuda:
            fuse_weight = fuse_weight.cuda()

        for xi, wi, raw_wi in zip(f_groups, w_groups, raw_w_groups):
            '''
            xi=([1,256,32,32])
            wi=([1,1024,256,3,3])
            raw_wi=([1,1024,256,4,4])
            O => output channel as a conv filter
            I => input channel as a conv filter
            xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
            wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
            raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
            '''
            # conv for compare
            escape_NaN = torch.FloatTensor([1e-4])   #创建一个张量
            if self.use_cuda:
                escape_NaN = escape_NaN.cuda()
            wi = wi[0]  # [L, C, k, k]  #wi=([1024,256,3,3])
            max_wi = torch.sqrt(reduce_sum(torch.pow(wi, 2) + escape_NaN, axis=[1, 2, 3], keepdim=True))  #([1024,1,1,1])
            wi_normed = wi / max_wi  #([1024,256,3,3])
            # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
            xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  #([1,1,1024,1024]) # xi: 1*c*H*W
            yi = F.conv2d(xi, wi_normed, stride=1)   #([1,1,1024,1024]) # [1, L, H, W]
            # conv implementation for fuse scores to encourage large patches
            if self.fuse:
                # make all of depth to spatial resolution
                yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  #([1,1,1024,1024])# (B=1, I=1, H=32*32, W=32*32)
                yi = same_padding(yi, [k, k], [1, 1], [1, 1]) #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])   #([1,32,32,32,32])# (B=1, 32, 32, 32, 32)
                yi = yi.permute(0, 2, 1, 4, 3)  #([1,32,32,32,32])
                yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3]) #([1,1,1024,1024])
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])  #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])   #([1,32,32,32,32])
                yi = yi.permute(0, 2, 1, 4, 3).contiguous()  #([1,32,32,32,32])
            yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)  #([1,1024,32,32])
            # softmax to match
            # print('yi.shape=',yi.shape)
            # print('mm.shape=', mm.shape)
            yi = yi * mm
            yi = F.softmax(yi*scale, dim=1)
            yi = yi * mm  # [1, L, H, W]

            offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W

            if int_bs != int_fs:
                # Normalize the offset value to match foreground dimension
                times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
                offset = ((offset + 1).float() * times - 1).to(torch.int64)
            offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W

            # deconv for patch pasting
            wi_center = raw_wi[0]
            # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
            yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
            y.append(yi)
            offsets.append(offset)

        y = torch.cat(y, dim=0)  # back to the mini-batch
        y.contiguous().view(raw_int_fs)

        offsets = torch.cat(offsets, dim=0)
        offsets = offsets.view(int_fs[0], 2, *int_fs[2:])

        # case1: visualize optical flow: minus current position
        h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
        w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
        ref_coordinate = torch.cat([h_add, w_add], dim=1)
        if self.use_cuda:
            ref_coordinate = ref_coordinate.cuda()

        offsets = offsets - ref_coordinate
        # flow = pt_flow_to_image(offsets)

        flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
        flow = flow.permute(0, 3, 1, 2)
        if self.use_cuda:
            flow = flow.cuda()
        # case2: visualize which pixels are attended
        # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))

        if self.rate != 1:
            flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest')
        # print('y.shape=',y.shape)
        # print('flow.shape=', flow.shape)

        return y, flow


class ContextualAttention64(nn.Module):
    def __init__(self, ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10,
                 fuse=True, use_cuda=False, device_ids=None):
        super(ContextualAttention64, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.rate = rate
        self.fuse_k = fuse_k
        self.softmax_scale = softmax_scale
        self.fuse = fuse
        self.use_cuda = use_cuda
        self.device_ids = device_ids


    def forward(self, f, b, mask=None):
        """ Contextual attention layer implementation.
        Contextual attention is first introduced in publication:
            Generative Image Inpainting with Contextual Attention, Yu et al.
        Args:
            f: Input feature to match (foreground).
            b: Input feature for match (background).
            mask: Input mask for b, indicating patches not available.
            ksize: Kernel size for contextual attention.
            stride: Stride for extracting patches from b.
            rate: Dilation for matching.
            softmax_scale: Scaled softmax for attention.
        Returns:
            torch.tensor: output
        """
        # get shapes
        # print('mask.shape=',mask.shape)
        # print('f.shape=', f.shape)
        raw_int_fs = list(f.size())   # b*c*h*w 【6,256,64,64,】
        raw_int_bs = list(b.size())   # b*c*h*w  【6,256,64,64,】

        # extract patches from background with stride and rate
        kernel = 2 * self.rate    #kernel=4
        # raw_w is extracted for reconstruction
        raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
                                      strides=[self.rate*self.stride,
                                               self.rate*self.stride],
                                      rates=[1, 1],
                                      padding='same') # [N, C*k*k, L]   # [6, 4096, 1024]  L为 patch的数量
        # raw_shape: [N, C, k, k, L]
        raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1) #([6,256,4,4,1024])
        raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k] #([6,1024,256,4,4])
        raw_w_groups = torch.split(raw_w, 1, dim=0)  #分成6个([1,1024,256,4,4])

        # downscaling foreground option: downscaling both foreground and
        # background for matching and use original background for reconstruction.
        f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        int_fs = list(f.size())     # b*c*h*w  #[6,256,32,32]
        int_bs = list(b.size())      #[6,256,32,32]
        f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension    #6个([1,256,32,32])
        # w shape: [N, C*k*k, L]
        w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([6,2304,1024])
        # w shape: [N, C, k, k, L]
        w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1) #([6,256,3,3,1024])
        w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]  #([6,1024,256,3,3])
        w_groups = torch.split(w, 1, dim=0)   #6个([1,1024,256,3,3])

        # process mask
        if mask is None:
            mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]])
            if self.use_cuda:
                mask = mask.cuda()
        else:

            mask = F.interpolate(mask, scale_factor=1./8., mode='nearest')  #([1,1,8,8])

        int_ms = list(mask.size()) #[1,1,8,8]
        # m shape: [N, C*k*k, L]
        m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([1,9,64])
        # m shape: [N, C, k, k, L]
        m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)  #([1,1,3,3,64])
        m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k] #([1,64,1,3,3])
        m = m[0]    # m shape: [L, C, k, k] #([64,1,3,3])
        # mm shape: [L, 1, 1, 1]
        mm = (reduce_mean(m, axis=[1, 2, 3], keepdim=True)==0.).to(torch.float32) #([64,1,1,1])
        mm = mm.permute(1, 0, 2, 3) # mm shape: [1, L, 1, 1] #([1,64,1,1])

        y = []
        offsets = []
        k = self.fuse_k   #k=3
        scale = self.softmax_scale    # to fit the PyTorch tensor image value range   #scale=10
        fuse_weight = torch.eye(k).view(1, 1, k, k)  # 1*1*k*k   #(1,1,3,3)
        if self.use_cuda:
            fuse_weight = fuse_weight.cuda()

        for xi, wi, raw_wi in zip(f_groups, w_groups, raw_w_groups):
            '''
            xi=([1,256,32,32])
            wi=([1,1024,256,3,3])
            raw_wi=([1,1024,256,4,4])
            O => output channel as a conv filter
            I => input channel as a conv filter
            xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
            wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
            raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
            '''
            # conv for compare
            escape_NaN = torch.FloatTensor([1e-4])   #创建一个张量
            if self.use_cuda:
                escape_NaN = escape_NaN.cuda()
            wi = wi[0]  # [L, C, k, k]  #wi=([1024,256,3,3])
            max_wi = torch.sqrt(reduce_sum(torch.pow(wi, 2) + escape_NaN, axis=[1, 2, 3], keepdim=True))  #([1024,1,1,1])
            wi_normed = wi / max_wi  #([1024,256,3,3])
            # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
            xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  #([1,1,1024,1024]) # xi: 1*c*H*W
            yi = F.conv2d(xi, wi_normed, stride=1)   #([1,1,1024,1024]) # [1, L, H, W]
            # conv implementation for fuse scores to encourage large patches
            if self.fuse:
                # make all of depth to spatial resolution
                yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  #([1,1,1024,1024])# (B=1, I=1, H=32*32, W=32*32)
                yi = same_padding(yi, [k, k], [1, 1], [1, 1]) #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])   #([1,32,32,32,32])# (B=1, 32, 32, 32, 32)
                yi = yi.permute(0, 2, 1, 4, 3)  #([1,32,32,32,32])
                yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3]) #([1,1,1024,1024])
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])  #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])   #([1,32,32,32,32])
                yi = yi.permute(0, 2, 1, 4, 3).contiguous()  #([1,32,32,32,32])
            yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)  #([1,1024,32,32])
            # softmax to match
            # print('yi.shape=',yi.shape)
            # print('mm.shape=', mm.shape)
            yi = yi * mm
            yi = F.softmax(yi*scale, dim=1)
            yi = yi * mm  # [1, L, H, W]

            offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W

            if int_bs != int_fs:
                # Normalize the offset value to match foreground dimension
                times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
                offset = ((offset + 1).float() * times - 1).to(torch.int64)
            offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W

            # deconv for patch pasting
            wi_center = raw_wi[0]
            # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
            yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
            y.append(yi)
            offsets.append(offset)

        y = torch.cat(y, dim=0)  # back to the mini-batch
        y.contiguous().view(raw_int_fs)

        offsets = torch.cat(offsets, dim=0)
        offsets = offsets.view(int_fs[0], 2, *int_fs[2:])

        # case1: visualize optical flow: minus current position
        h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
        w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
        ref_coordinate = torch.cat([h_add, w_add], dim=1)
        if self.use_cuda:
            ref_coordinate = ref_coordinate.cuda()

        offsets = offsets - ref_coordinate
        # flow = pt_flow_to_image(offsets)

        flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
        flow = flow.permute(0, 3, 1, 2)
        if self.use_cuda:
            flow = flow.cuda()
        # case2: visualize which pixels are attended
        # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))

        if self.rate != 1:
            flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest')
        # print('y.shape=',y.shape)
        # print('flow.shape=', flow.shape)

        return y, flow


class ContextualAttention32(nn.Module):
    def __init__(self, ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10,
                 fuse=True, use_cuda=False, device_ids=None):
        super(ContextualAttention32, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.rate = rate
        self.fuse_k = fuse_k
        self.softmax_scale = softmax_scale
        self.fuse = fuse
        self.use_cuda = use_cuda
        self.device_ids = device_ids


    def forward(self, f, b, mask=None):
        """ Contextual attention layer implementation.
        Contextual attention is first introduced in publication:
            Generative Image Inpainting with Contextual Attention, Yu et al.
        Args:
            f: Input feature to match (foreground).
            b: Input feature for match (background).
            mask: Input mask for b, indicating patches not available.
            ksize: Kernel size for contextual attention.
            stride: Stride for extracting patches from b.
            rate: Dilation for matching.
            softmax_scale: Scaled softmax for attention.
        Returns:
            torch.tensor: output
        """
        # get shapes
        # print('mask.shape=',mask.shape)
        # print('f.shape=', f.shape)
        raw_int_fs = list(f.size())   # b*c*h*w 【6,256,64,64,】
        raw_int_bs = list(b.size())   # b*c*h*w  【6,256,64,64,】

        # extract patches from background with stride and rate
        kernel = 2 * self.rate    #kernel=4
        # raw_w is extracted for reconstruction
        raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
                                      strides=[self.rate*self.stride,
                                               self.rate*self.stride],
                                      rates=[1, 1],
                                      padding='same') # [N, C*k*k, L]   # [6, 4096, 1024]  L为 patch的数量
        # raw_shape: [N, C, k, k, L]
        raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1) #([6,256,4,4,1024])
        raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k] #([6,1024,256,4,4])
        raw_w_groups = torch.split(raw_w, 1, dim=0)  #分成6个([1,1024,256,4,4])

        # downscaling foreground option: downscaling both foreground and
        # background for matching and use original background for reconstruction.
        f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        int_fs = list(f.size())     # b*c*h*w  #[6,256,32,32]
        int_bs = list(b.size())      #[6,256,32,32]
        f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension    #6个([1,256,32,32])
        # w shape: [N, C*k*k, L]
        w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([6,2304,1024])
        # w shape: [N, C, k, k, L]
        w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1) #([6,256,3,3,1024])
        w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]  #([6,1024,256,3,3])
        w_groups = torch.split(w, 1, dim=0)   #6个([1,1024,256,3,3])

        # process mask
        if mask is None:
            mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]])
            if self.use_cuda:
                mask = mask.cuda()
        else:

            mask = F.interpolate(mask, scale_factor=1./16., mode='nearest')  #([1,1,8,8])

        int_ms = list(mask.size()) #[1,1,8,8]
        # m shape: [N, C*k*k, L]
        m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([1,9,64])
        # m shape: [N, C, k, k, L]
        m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)  #([1,1,3,3,64])
        m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k] #([1,64,1,3,3])
        m = m[0]    # m shape: [L, C, k, k] #([64,1,3,3])
        # mm shape: [L, 1, 1, 1]
        mm = (reduce_mean(m, axis=[1, 2, 3], keepdim=True)==0.).to(torch.float32) #([64,1,1,1])
        mm = mm.permute(1, 0, 2, 3) # mm shape: [1, L, 1, 1] #([1,64,1,1])

        y = []
        offsets = []
        k = self.fuse_k   #k=3
        scale = self.softmax_scale    # to fit the PyTorch tensor image value range   #scale=10
        fuse_weight = torch.eye(k).view(1, 1, k, k)  # 1*1*k*k   #(1,1,3,3)
        if self.use_cuda:
            fuse_weight = fuse_weight.cuda()

        for xi, wi, raw_wi in zip(f_groups, w_groups, raw_w_groups):
            '''
            xi=([1,256,32,32])
            wi=([1,1024,256,3,3])
            raw_wi=([1,1024,256,4,4])
            O => output channel as a conv filter
            I => input channel as a conv filter
            xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
            wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
            raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
            '''
            # conv for compare
            escape_NaN = torch.FloatTensor([1e-4])   #创建一个张量
            if self.use_cuda:
                escape_NaN = escape_NaN.cuda()
            wi = wi[0]  # [L, C, k, k]  #wi=([1024,256,3,3])
            max_wi = torch.sqrt(reduce_sum(torch.pow(wi, 2) + escape_NaN, axis=[1, 2, 3], keepdim=True))  #([1024,1,1,1])
            wi_normed = wi / max_wi  #([1024,256,3,3])
            # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
            xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  #([1,1,1024,1024]) # xi: 1*c*H*W
            yi = F.conv2d(xi, wi_normed, stride=1)   #([1,1,1024,1024]) # [1, L, H, W]
            # conv implementation for fuse scores to encourage large patches
            if self.fuse:
                # make all of depth to spatial resolution
                yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  #([1,1,1024,1024])# (B=1, I=1, H=32*32, W=32*32)
                yi = same_padding(yi, [k, k], [1, 1], [1, 1]) #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])   #([1,32,32,32,32])# (B=1, 32, 32, 32, 32)
                yi = yi.permute(0, 2, 1, 4, 3)  #([1,32,32,32,32])
                yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3]) #([1,1,1024,1024])
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])  #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])   #([1,32,32,32,32])
                yi = yi.permute(0, 2, 1, 4, 3).contiguous()  #([1,32,32,32,32])
            yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)  #([1,1024,32,32])
            # softmax to match
            # print('yi.shape=',yi.shape)
            # print('mm.shape=', mm.shape)
            yi = yi * mm
            yi = F.softmax(yi*scale, dim=1)
            yi = yi * mm  # [1, L, H, W]

            offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W

            if int_bs != int_fs:
                # Normalize the offset value to match foreground dimension
                times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
                offset = ((offset + 1).float() * times - 1).to(torch.int64)
            offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W

            # deconv for patch pasting
            wi_center = raw_wi[0]
            # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
            yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
            y.append(yi)
            offsets.append(offset)

        y = torch.cat(y, dim=0)  # back to the mini-batch
        y.contiguous().view(raw_int_fs)

        offsets = torch.cat(offsets, dim=0)
        offsets = offsets.view(int_fs[0], 2, *int_fs[2:])

        # case1: visualize optical flow: minus current position
        h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
        w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
        ref_coordinate = torch.cat([h_add, w_add], dim=1)
        if self.use_cuda:
            ref_coordinate = ref_coordinate.cuda()

        offsets = offsets - ref_coordinate
        # flow = pt_flow_to_image(offsets)

        flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
        flow = flow.permute(0, 3, 1, 2)
        if self.use_cuda:
            flow = flow.cuda()
        # case2: visualize which pixels are attended
        # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))

        if self.rate != 1:
            flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest')
        # print('y.shape=',y.shape)
        # print('flow.shape=', flow.shape)

        return y, flow


class ContextualAttention16(nn.Module):
    def __init__(self, ksize=3, stride=1, rate=2, fuse_k=3, softmax_scale=10,
                 fuse=True, use_cuda=False, device_ids=None):
        super(ContextualAttention16, self).__init__()
        self.ksize = ksize
        self.stride = stride
        self.rate = rate
        self.fuse_k = fuse_k
        self.softmax_scale = softmax_scale
        self.fuse = fuse
        self.use_cuda = use_cuda
        self.device_ids = device_ids


    def forward(self, f, b, mask=None):
        """ Contextual attention layer implementation.
        Contextual attention is first introduced in publication:
            Generative Image Inpainting with Contextual Attention, Yu et al.
        Args:
            f: Input feature to match (foreground).
            b: Input feature for match (background).
            mask: Input mask for b, indicating patches not available.
            ksize: Kernel size for contextual attention.
            stride: Stride for extracting patches from b.
            rate: Dilation for matching.
            softmax_scale: Scaled softmax for attention.
        Returns:
            torch.tensor: output
        """
        # get shapes
        # print('mask.shape=',mask.shape)
        # print('f.shape=', f.shape)
        raw_int_fs = list(f.size())   # b*c*h*w 【6,256,64,64,】
        raw_int_bs = list(b.size())   # b*c*h*w  【6,256,64,64,】

        # extract patches from background with stride and rate
        kernel = 2 * self.rate    #kernel=4
        # raw_w is extracted for reconstruction
        raw_w = extract_image_patches(b, ksizes=[kernel, kernel],
                                      strides=[self.rate*self.stride,
                                               self.rate*self.stride],
                                      rates=[1, 1],
                                      padding='same') # [N, C*k*k, L]   # [6, 4096, 1024]  L为 patch的数量
        # raw_shape: [N, C, k, k, L]
        raw_w = raw_w.view(raw_int_bs[0], raw_int_bs[1], kernel, kernel, -1) #([6,256,4,4,1024])
        raw_w = raw_w.permute(0, 4, 1, 2, 3)    # raw_shape: [N, L, C, k, k] #([6,1024,256,4,4])
        raw_w_groups = torch.split(raw_w, 1, dim=0)  #分成6个([1,1024,256,4,4])

        # downscaling foreground option: downscaling both foreground and
        # background for matching and use original background for reconstruction.
        f = F.interpolate(f, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        b = F.interpolate(b, scale_factor=1./self.rate, mode='nearest')#([6,256,32,32])
        int_fs = list(f.size())     # b*c*h*w  #[6,256,32,32]
        int_bs = list(b.size())      #[6,256,32,32]
        f_groups = torch.split(f, 1, dim=0)  # split tensors along the batch dimension    #6个([1,256,32,32])
        # w shape: [N, C*k*k, L]
        w = extract_image_patches(b, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([6,2304,1024])
        # w shape: [N, C, k, k, L]
        w = w.view(int_bs[0], int_bs[1], self.ksize, self.ksize, -1) #([6,256,3,3,1024])
        w = w.permute(0, 4, 1, 2, 3)    # w shape: [N, L, C, k, k]  #([6,1024,256,3,3])
        w_groups = torch.split(w, 1, dim=0)   #6个([1,1024,256,3,3])

        # process mask
        if mask is None:
            mask = torch.zeros([int_bs[0], 1, int_bs[2], int_bs[3]])
            if self.use_cuda:
                mask = mask.cuda()
        else:

            mask = F.interpolate(mask, scale_factor=1./32., mode='nearest')  #([1,1,8,8])

        int_ms = list(mask.size()) #[1,1,8,8]
        # m shape: [N, C*k*k, L]
        m = extract_image_patches(mask, ksizes=[self.ksize, self.ksize],
                                  strides=[self.stride, self.stride],
                                  rates=[1, 1],
                                  padding='same')  #([1,9,64])
        # m shape: [N, C, k, k, L]
        m = m.view(int_ms[0], int_ms[1], self.ksize, self.ksize, -1)  #([1,1,3,3,64])
        m = m.permute(0, 4, 1, 2, 3)    # m shape: [N, L, C, k, k] #([1,64,1,3,3])
        m = m[0]    # m shape: [L, C, k, k] #([64,1,3,3])
        # mm shape: [L, 1, 1, 1]
        mm = (reduce_mean(m, axis=[1, 2, 3], keepdim=True)==0.).to(torch.float32) #([64,1,1,1])
        mm = mm.permute(1, 0, 2, 3) # mm shape: [1, L, 1, 1] #([1,64,1,1])

        y = []
        offsets = []
        k = self.fuse_k   #k=3
        scale = self.softmax_scale    # to fit the PyTorch tensor image value range   #scale=10
        fuse_weight = torch.eye(k).view(1, 1, k, k)  # 1*1*k*k   #(1,1,3,3)
        if self.use_cuda:
            fuse_weight = fuse_weight.cuda()

        for xi, wi, raw_wi in zip(f_groups, w_groups, raw_w_groups):
            '''
            xi=([1,256,32,32])
            wi=([1,1024,256,3,3])
            raw_wi=([1,1024,256,4,4])
            O => output channel as a conv filter
            I => input channel as a conv filter
            xi : separated tensor along batch dimension of front; (B=1, C=128, H=32, W=32)
            wi : separated patch tensor along batch dimension of back; (B=1, O=32*32, I=128, KH=3, KW=3)
            raw_wi : separated tensor along batch dimension of back; (B=1, I=32*32, O=128, KH=4, KW=4)
            '''
            # conv for compare
            escape_NaN = torch.FloatTensor([1e-4])   #创建一个张量
            if self.use_cuda:
                escape_NaN = escape_NaN.cuda()
            wi = wi[0]  # [L, C, k, k]  #wi=([1024,256,3,3])
            max_wi = torch.sqrt(reduce_sum(torch.pow(wi, 2) + escape_NaN, axis=[1, 2, 3], keepdim=True))  #([1024,1,1,1])
            wi_normed = wi / max_wi  #([1024,256,3,3])
            # xi shape: [1, C, H, W], yi shape: [1, L, H, W]
            xi = same_padding(xi, [self.ksize, self.ksize], [1, 1], [1, 1])  #([1,1,1024,1024]) # xi: 1*c*H*W
            yi = F.conv2d(xi, wi_normed, stride=1)   #([1,1,1024,1024]) # [1, L, H, W]
            # conv implementation for fuse scores to encourage large patches
            if self.fuse:
                # make all of depth to spatial resolution
                yi = yi.view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3])  #([1,1,1024,1024])# (B=1, I=1, H=32*32, W=32*32)
                yi = same_padding(yi, [k, k], [1, 1], [1, 1]) #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  # (B=1, C=1, H=32*32, W=32*32)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[2], int_bs[3], int_fs[2], int_fs[3])   #([1,32,32,32,32])# (B=1, 32, 32, 32, 32)
                yi = yi.permute(0, 2, 1, 4, 3)  #([1,32,32,32,32])
                yi = yi.contiguous().view(1, 1, int_bs[2]*int_bs[3], int_fs[2]*int_fs[3]) #([1,1,1024,1024])
                yi = same_padding(yi, [k, k], [1, 1], [1, 1])  #([1,1,1026,1026])
                yi = F.conv2d(yi, fuse_weight, stride=1)  #([1,1,1024,1024])
                yi = yi.contiguous().view(1, int_bs[3], int_bs[2], int_fs[3], int_fs[2])   #([1,32,32,32,32])
                yi = yi.permute(0, 2, 1, 4, 3).contiguous()  #([1,32,32,32,32])
            yi = yi.view(1, int_bs[2] * int_bs[3], int_fs[2], int_fs[3])  # (B=1, C=32*32, H=32, W=32)  #([1,1024,32,32])
            # softmax to match
            # print('yi.shape=',yi.shape)
            # print('mm.shape=', mm.shape)
            yi = yi * mm
            yi = F.softmax(yi*scale, dim=1)
            yi = yi * mm  # [1, L, H, W]

            offset = torch.argmax(yi, dim=1, keepdim=True)  # 1*1*H*W

            if int_bs != int_fs:
                # Normalize the offset value to match foreground dimension
                times = float(int_fs[2] * int_fs[3]) / float(int_bs[2] * int_bs[3])
                offset = ((offset + 1).float() * times - 1).to(torch.int64)
            offset = torch.cat([offset//int_fs[3], offset%int_fs[3]], dim=1)  # 1*2*H*W

            # deconv for patch pasting
            wi_center = raw_wi[0]
            # yi = F.pad(yi, [0, 1, 0, 1])    # here may need conv_transpose same padding
            yi = F.conv_transpose2d(yi, wi_center, stride=self.rate, padding=1) / 4.  # (B=1, C=128, H=64, W=64)
            y.append(yi)
            offsets.append(offset)

        y = torch.cat(y, dim=0)  # back to the mini-batch
        y.contiguous().view(raw_int_fs)

        offsets = torch.cat(offsets, dim=0)
        offsets = offsets.view(int_fs[0], 2, *int_fs[2:])

        # case1: visualize optical flow: minus current position
        h_add = torch.arange(int_fs[2]).view([1, 1, int_fs[2], 1]).expand(int_fs[0], -1, -1, int_fs[3])
        w_add = torch.arange(int_fs[3]).view([1, 1, 1, int_fs[3]]).expand(int_fs[0], -1, int_fs[2], -1)
        ref_coordinate = torch.cat([h_add, w_add], dim=1)
        if self.use_cuda:
            ref_coordinate = ref_coordinate.cuda()

        offsets = offsets - ref_coordinate
        # flow = pt_flow_to_image(offsets)

        flow = torch.from_numpy(flow_to_image(offsets.permute(0, 2, 3, 1).cpu().data.numpy())) / 255.
        flow = flow.permute(0, 3, 1, 2)
        if self.use_cuda:
            flow = flow.cuda()
        # case2: visualize which pixels are attended
        # flow = torch.from_numpy(highlight_flow((offsets * mask.long()).cpu().data.numpy()))

        if self.rate != 1:
            flow = F.interpolate(flow, scale_factor=self.rate*4, mode='nearest')
        # print('y.shape=',y.shape)
        # print('flow.shape=', flow.shape)

        return y, flow

